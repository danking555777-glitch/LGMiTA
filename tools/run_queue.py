"""Sequential, resumable experiment queue.

Why a Python runner instead of a shell script: the Windows execution policy
blocks ``.ps1`` files here, and the DSH sandbox forbids the named pipes that
``DataLoader(num_workers>0)`` needs.  Child output goes straight to a file
handle (no pipes), and every run is skipped if its ``last.pth`` already
exists, so the queue can be killed and restarted at any time.

WHAT IT RUNS (640 / 20% COCO / 36 ep)

  decisive pair
    V-C2ctl  seed 0  initialized from V-C2 seed 0   (the control, re-run)
    V-LG2ctl seed 0  initialized from V-C2 seed 0   (the variant)

    Two configs that differ by one module do not share an initialisation even
    under the same --seed: parameter init draws from one global RNG stream, so
    inserting a module shifts every later draw.  Measured on this repo,
    V-C2 vs V-LG2 -> 118/684 same-shaped tensors differ (whole 6-layer decoder
    plus PAN).  The variant therefore trains with --init-from/--restore-rng,
    and the control is re-run through the identical pipeline so that the
    augmentation RNG is shared as well.

  seed extension (six runs)
    V-C3  seeds 3, 4
    V-C2  seeds 3, 4
    V-LG2 seeds 3, 4   (+ a controlled twin for each seed)

COST (measured: 7.2 GB peak, one job at a time)
    workers=0  ~16.4 h per run  -> ~131 h for all eight
    workers=4  ~11.0 h per run  ->  ~88 h for all eight

Usage
    python tools/run_queue.py --dry-run
    python tools/run_queue.py --phase decisive
    python tools/run_queue.py                 # everything
    python tools/run_queue.py --workers 4     # run this yourself, outside the sandbox, for 1.6x
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOG_DIR = os.path.join(ROOT, "output", "20pct", "logs")
INIT_DIR = os.path.join(ROOT, "output", "20pct", "inits")
CTL_DIR = os.path.join(ROOT, "output", "20pct", "controlled")
QUEUE_LOG = os.path.join(LOG_DIR, "controlled_seeds_queue.log")

CONFIGS = {
    "V-C3": "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml",
    "V-C2": "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml",
    "V-LG2": "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml",
}

# R3 pivot screen: does global context at the stride-16 level help at all?
# 16 epochs, 640, 20% COCO -> ~7 h per run at num_workers=0.
PIVOT = [
    ("R3-A", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4p5_vanilla_16e.yml", 16),
    ("R3-B", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml", 16),
    ("R3-C", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4p5_mita_16e.yml", 16),
]

# R3 seed extension: confirm the P4 gain is not a lucky seed before spending
# 167 GPU-h on P3.  R3-A and R3-B only -- R3-C is the redundancy check and its
# sign is already clear from seed 0.
PIVOT_SEEDS = [
    ("R3-A_seed1", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4p5_vanilla_16e.yml", 16, 1),
    ("R3-A_seed2", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4p5_vanilla_16e.yml", 16, 2),
    ("R3-B_seed1", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml", 16, 1),
    ("R3-B_seed2", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml", 16, 2),
]

# P3 placement study at 1280 (the paper's crux). Ordered by value, not by
# cost. Baseline for all of them is the existing 1280 run whose encoder index
# list is [2] only (last_24ep.pth gives 43.6 AP at 24 epochs).
#
# P3-B5 and P3-B16 are the same config except for the landmark budget, so they
# form a clean single-variable ablation: 25 landmarks each covering 256x256 px
# versus 256 landmarks each covering 80x80 px.
P3 = [
    ("P3-B8",  "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_mita_p8_24e.yml", 24),
    ("P3-C",   "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_msda_24e.yml", 24),
    ("P3-B5",  "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_mita_p5_24e.yml", 24),
    ("P3-A",   "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_vanilla_24e.yml", 24),
]

# R3-B at the full 36-epoch schedule: does the +0.5 P4 gain survive, or does it
# decay the way AIFI-MiTA's did (+1.18 at 8ep -> +0.18 at 36ep)?
# One run, ~15 GPU-h.  Compared against the existing V-C3 5-seed 36-epoch
# result (45.43 +- 0.27), so no new baseline is required.
R3B36 = [
    ("R3-B_36ep", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml", 36),
]

# Reproducibility floor: the SAME config and seed as R3-B, run twice more.
# Needed because the 36-epoch repeat of R3-B seed 0 landed 0.73 AP below the
# 16-epoch run at epoch 15 despite identical hyperparameters.
REPRO = [
    ("R3-B_repro1", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml", 16, 0),
    ("R3-B_repro2", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml", 16, 0),
]

# Phase 1 "solidify": extend V-C2 and V-LG2 from 5 to 7 paired seeds.
# Same recipe (non-annealed 36ep) as the existing runs so the samples stay
# comparable.  4 runs x ~15 GPU-h = ~60 GPU-h.
SOLIDIFY = [
    ("V-C2_seed5",  "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml",  36, 5),
    ("V-C2_seed6",  "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml",  36, 6),
    ("V-LG2_seed5", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml", 36, 5),
    ("V-LG2_seed6", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml", 36, 6),
]

# Phase 2 "anneal": one seed of each of the three configs on the annealed
# 36-epoch schedule, to check the effect survives once the LR actually decays.
ANNEAL = [
    ("V-C3_anneal36",  "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_36e_anneal.yml", 36, 0),
    ("V-C2_anneal36",  "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_36e_anneal.yml", 36, 0),
    ("V-LG2_anneal36", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_36e_anneal.yml", 36, 0),
]

# Dose-response probe: the learned gate settles at |gamma| ~ 0.14 with
# global_scale 0.1, i.e. the branch contributes ~1.4% of the fused output.
# Raising global_scale tests whether 1.4% is near optimal or merely under-used.
# 2 runs x ~15 GPU-h.
DOSE = [
    ("V-LG2_gs05", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_gs05_36e.yml", 36, 0),
    ("V-LG2_gs10", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_gs10_36e.yml", 36, 0),
]

# R2 long-schedule re-validation: the LG effect keeps growing after epoch 20,
# so 36 epochs may under-state it. 72 epochs is the RT-DETRv2 standard.
LONG = [
    ("V-C3-72", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml", 72),
    ("V-LG2-72", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml", 72),
]


# A transient native crash (exit 0xC0000005) should cost one epoch, not the
# whole queue.  Each run gets RETRIES extra attempts, each resuming from its
# own checkpoint.
RETRIES = 2
FAILED = []


def log(message):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    with open(QUEUE_LOG, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(cmd, log_path, dry_run):
    log("  cmd: " + " ".join(cmd))
    if dry_run:
        return 0
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    start = time.time()
    with open(log_path, "ab") as handle:          # no pipes: write straight to a file
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - start
    log(f"  exit={proc.returncode} elapsed={elapsed / 3600:.2f} h")
    return proc.returncode


def completed_epochs(out_dir):
    """Number of finished epochs, derived from the highest logged epoch.

    Counting lines is wrong when a shutdown lands between the checkpoint write
    and the log append: the run has completed N epochs but only N-1 log lines.
    ``max(epoch) + 1`` tolerates the gap.
    """
    path = os.path.join(ROOT, out_dir, "log.txt")
    if not os.path.exists(path):
        return 0
    highest = -1
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if '"test_coco_eval_bbox"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            epoch = record.get("epoch")
            if isinstance(epoch, int) and epoch > highest:
                highest = epoch
    return highest + 1


def run_state(out_dir, target_epochs):
    """Classify a run directory: 'fresh', 'resume' or 'done'.

    A killed run has last.pth but too few logged epochs; treating that as
    'done' is how an interrupted run silently ends up missing from the paper's
    tables.
    """
    if not os.path.exists(os.path.join(ROOT, out_dir, "last.pth")):
        return "fresh"
    return "done" if completed_epochs(out_dir) >= target_epochs else "resume"


def make_init(name, seed, dry_run):
    out = os.path.join(INIT_DIR, f"{name}_seed{seed}.pth")
    if os.path.exists(out):
        log(f"init exists, skip: {out}")
        return out
    log(f"make_init {name} seed{seed}")
    rc = run([PY, "tools/make_init.py", "-c", CONFIGS[name], "--seed", str(seed),
              "--out", out],
             os.path.join(LOG_DIR, f"init_{name}_seed{seed}.log"), dry_run)
    if rc != 0:
        raise SystemExit(f"make_init failed for {name} seed{seed}")
    return out


def train(name, seed, out_dir, init_from, tag, workers, dry_run):
    epochs = 36
    state = run_state(out_dir, epochs)
    if state == "done":
        log(f"done, skip: {out_dir} ({completed_epochs(out_dir)} epochs)")
        return
    cmd = [PY, "-u", "tools/train.py",
           "-c", CONFIGS[name],
           "--seed", str(seed),
           "--use-amp",
           "--output-dir", out_dir,
           "-u", f"epoches={epochs}",
           f"train_dataloader.num_workers={workers}",
           f"val_dataloader.num_workers={workers}"]
    if state == "resume":
        cmd += ["-r", os.path.join(out_dir, "last.pth")]
        log(f"RESUME {tag} from epoch {completed_epochs(out_dir)} -> {out_dir}")
    else:
        log(f"START {tag} (workers={workers}) -> {out_dir}")
    if init_from:
        cmd += ["--init-from", init_from, "--restore-rng"]
    log_path = os.path.join(LOG_DIR, f"{tag}.log")
    for attempt in range(RETRIES + 1):
        if attempt:
            # Re-derive the command so the retry resumes from the checkpoint
            # the previous attempt left behind.
            state = run_state(out_dir, epochs)
            if state == "done":
                log(f"RETRY {tag}: run completed during the failed attempt")
                return True
            resume_cmd = [c for c in cmd if c not in ("-r",)]
            resume_cmd = [c for c in resume_cmd
                          if c != os.path.join(out_dir, "last.pth")]
            if state == "resume" and "-r" not in resume_cmd:
                resume_cmd += ["-r", os.path.join(out_dir, "last.pth")]
            cmd = resume_cmd
            log(f"RETRY {tag} attempt {attempt + 1}/{RETRIES + 1} "
                f"(from epoch {completed_epochs(out_dir)})")
        rc = run(cmd, log_path, dry_run)
        if rc == 0:
            return True
        log(f"ATTEMPT FAILED {tag} rc={rc}")
    log(f"GIVING UP {tag} after {RETRIES + 1} attempts")
    FAILED.append(tag)
    return False


def train_cfg(tag, cfg_path, epochs, out_dir, workers, dry_run, init_from=None,
              seed=0):
    """Train an arbitrary config (used by the pivot / long / p3 phases)."""
    state = run_state(out_dir, epochs)
    if state == "done":
        log(f"done, skip: {out_dir} ({completed_epochs(out_dir)} epochs)")
        return
    cmd = [PY, "-u", "tools/train.py",
           "-c", cfg_path,
           "--seed", str(seed),
           "--use-amp",
           "--output-dir", out_dir,
           "-u", f"epoches={epochs}",
           f"train_dataloader.num_workers={workers}",
           f"val_dataloader.num_workers={workers}"]
    if state == "resume":
        cmd += ["-r", os.path.join(out_dir, "last.pth")]
        log(f"RESUME {tag} from epoch {completed_epochs(out_dir)} -> {out_dir}")
    else:
        log(f"START {tag} (ep={epochs} workers={workers}) -> {out_dir}")
    if init_from:
        cmd += ["--init-from", init_from, "--restore-rng"]
    log_path = os.path.join(LOG_DIR, f"{tag}.log")
    for attempt in range(RETRIES + 1):
        if attempt:
            state = run_state(out_dir, epochs)
            if state == "done":
                log(f"RETRY {tag}: run completed during the failed attempt")
                return True
            retry_cmd = [c for c in cmd if c != "-r"]
            retry_cmd = [c for c in retry_cmd
                         if c != os.path.join(out_dir, "last.pth")]
            if state == "resume":
                retry_cmd += ["-r", os.path.join(out_dir, "last.pth")]
            cmd = retry_cmd
            log(f"RETRY {tag} attempt {attempt + 1}/{RETRIES + 1} "
                f"(from epoch {completed_epochs(out_dir)})")
        rc = run(cmd, log_path, dry_run)
        if rc == 0:
            return True
        log(f"ATTEMPT FAILED {tag} rc={rc}")
    log(f"GIVING UP {tag} after {RETRIES + 1} attempts")
    FAILED.append(tag)
    return False


def phase_summary(phase):
    """List anything that never finished, so a failure cannot vanish."""
    if FAILED:
        log(f"PHASE {phase} finished WITH FAILURES: {FAILED}")
    else:
        log(f"PHASE {phase} finished cleanly")


def postprocess(tag, dry_run):
    """Regenerate docs/auto_report.md so the numbers are ready without waiting
    for anyone to run a script by hand."""
    log(f"postprocess ({tag})")
    rc = run([PY, "tools/postprocess_results.py"], os.path.join(LOG_DIR, "postprocess.log"), dry_run)
    if rc != 0:
        log(f"WARNING: postprocess failed ({tag}), rc={rc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "decisive", "seeds", "pivot", "r3seeds",
                            "r3b36", "repro", "dose", "solidify",
                            "anneal", "next", "long", "p3"],
                        default="all")
    parser.add_argument("--workers", type=int, choices=[0, 4], default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for path in (LOG_DIR, INIT_DIR, CTL_DIR):
        os.makedirs(path, exist_ok=True)

    log(f"=============== queue start phase={args.phase} workers={args.workers} "
        f"dry_run={args.dry_run} ===============")

    if args.phase in ("all", "decisive"):
        init0 = make_init("V-C2", 0, args.dry_run)
        train("V-C2", 0, os.path.join(CTL_DIR, "V-C2ctl_seed0"), init0,
              "ctl_V-C2_seed0", args.workers, args.dry_run)
        train("V-LG2", 0, os.path.join(CTL_DIR, "V-LG2ctl_seed0"), init0,
              "ctl_V-LG2_seed0", args.workers, args.dry_run)
        phase_summary("DECISIVE")
        postprocess("decisive", args.dry_run)

    if args.phase in ("all", "seeds"):
        # One seed group at a time: seed 3 first (it already has a partial
        # V-C3 run), so a complete 4-seed table plus the second controlled
        # point lands before seed 4 costs another ~60 GPU-h.
        for seed in (3, 4):
            train("V-C3", seed, f"output/20pct/seeds/seed{seed}/V-C3", None,
                  f"seed{seed}_V-C3", args.workers, args.dry_run)
            init = make_init("V-C2", seed, args.dry_run)
            train("V-C2", seed, f"output/20pct/seeds/seed{seed}/V-C2", None,
                  f"seed{seed}_V-C2", args.workers, args.dry_run)
            train("V-LG2", seed, os.path.join(CTL_DIR, f"V-LG2ctl_seed{seed}"), init,
                  f"ctl_V-LG2_seed{seed}", args.workers, args.dry_run)
            train("V-LG2", seed, f"output/20pct/seeds/seed{seed}/V-LG2", None,
                  f"seed{seed}_V-LG2", args.workers, args.dry_run)
        phase_summary("SEEDS")

    # ------------------------------------------------------------------ pivot
    # Cheap insurance: if the LG route does not hold up at 72 epochs, we need a
    # second, already-validated direction.  ~21 GPU-h for three 16-epoch runs.
    if args.phase == "pivot":
        for tag, cfg, ep in PIVOT:
            train_cfg(tag, cfg, ep, f"output/20pct/pivot/{tag}", args.workers, args.dry_run)
        phase_summary("PIVOT")

    # -------------------------------------------------------------- r3 seeds
    # 4 runs, ~27 GPU-h: gives R3-A and R3-B three seeds each.
    if args.phase == "r3seeds":
        for tag, cfg, ep, seed in PIVOT_SEEDS:
            train_cfg(tag, cfg, ep, f"output/20pct/pivot/{tag}",
                      args.workers, args.dry_run, seed=seed)
        phase_summary("R3SEEDS")

    # ------------------------------------------------------------------- long
    # 72 epochs is the RT-DETRv2 standard schedule; the LG effect still grows at
    # epoch 35, so 36 epochs may under-state it.  ~59 GPU-h for two runs.
    if args.phase == "long":
        for tag, cfg, ep in LONG:
            train_cfg(tag, cfg, ep, f"output/20pct/long/{tag}", args.workers, args.dry_run)
        phase_summary("LONG")

    # -------------------------------------------------------------------- p3
    # 1280, 24 epochs, three runs: MiTA / deformable / vanilla at P3.
    # Roughly 27 + 27 + 58 GPU-h; P3-A is 2.26x the baseline cost by design.
    if args.phase == "p3":
        for tag, cfg, ep in P3:
            train_cfg(tag, cfg, ep, f"output/20pct/p3/{tag}", args.workers, args.dry_run)
        phase_summary("P3")

    # ----------------------------------------------------------------- r3b36
    # 36-epoch persistence check for the P4 gain, before P3.
    if args.phase == "r3b36":
        for tag, cfg, ep in R3B36:
            train_cfg(tag, cfg, ep, f"output/20pct/pivot/{tag}", args.workers, args.dry_run)
        phase_summary("R3B36")

    # ------------------------------------------------------------------- repro
    # Two extra copies of R3-B seed 0 to size the run-to-run noise.
    if args.phase == "repro":
        for tag, cfg, ep, seed in REPRO:
            train_cfg(tag, cfg, ep, f"output/20pct/pivot/{tag}",
                      args.workers, args.dry_run, seed=seed)
        phase_summary("REPRO")

    # ------------------------------------------------------------------- dose
    if args.phase in ("dose", "next"):
        for tag, cfg, ep, seed in DOSE:
            train_cfg(tag, cfg, ep, f"output/20pct/dose/{tag}",
                      args.workers, args.dry_run, seed=seed)
        phase_summary("DOSE")

    # --------------------------------------------------------------- solidify
    # Phase 1: n=5 -> n=7 on the paired V-LG2 / V-C2 comparison.
    if args.phase in ("solidify", "next"):
        for tag, cfg, ep, seed in SOLIDIFY:
            train_cfg(tag, cfg, ep, f"output/20pct/seeds/seed{seed}/{tag.split('_')[0]}",
                      args.workers, args.dry_run, seed=seed)
        phase_summary("SOLIDIFY")

    # ----------------------------------------------------------------- anneal
    # Phase 2: does the effect survive with a decaying learning rate?
    if args.phase in ("anneal", "next"):
        for tag, cfg, ep, seed in ANNEAL:
            train_cfg(tag, cfg, ep, f"output/20pct/anneal/{tag}",
                      args.workers, args.dry_run, seed=seed)
        phase_summary("ANNEAL")

    postprocess("final", args.dry_run)
    log("=============== all done ===============")
    return 0


if __name__ == "__main__":
    sys.exit(main())
