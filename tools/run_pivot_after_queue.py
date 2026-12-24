"""Start a queued phase as soon as an earlier one frees the GPU.

The GPU only fits one 640 run at a time (about 10 GB of 16 GB), so phases
cannot overlap.  This waiter blocks until a sentinel file appears and then
hands the GPU over to ``run_queue.py --phase <phase>``.

It is deliberately dumb and deterministic: a single sentinel file, no process
sniffing.  If the earlier phase dies half way the waiter simply times out and
exits without starting anything, so nothing is launched twice.

Usage
    # R3 pivot screen after the seed queue
    python tools/run_pivot_after_queue.py \
        --sentinel output/20pct/seeds/seed4/V-LG2/last.pth --phase pivot

    # R2 long schedule after the R3 screen
    python tools/run_pivot_after_queue.py \
        --sentinel output/20pct/pivot/R3-C/last.pth --phase long
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOG_DIR = os.path.join(ROOT, "output", "20pct", "logs")

DEFAULT_SENTINEL = "output/20pct/seeds/seed4/V-LG2/last.pth"


def log(message, name):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    with open(os.path.join(LOG_DIR, f"waiter_{name}.log"), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentinel", default=DEFAULT_SENTINEL)
    parser.add_argument("--phase",
                        choices=["pivot", "r3seeds", "r3b36", "repro", "dose",
                                 "solidify", "anneal", "next", "long", "p3"],
                        default="pivot")
    parser.add_argument("--sentinel-epochs", type=int, default=36,
                        help='finished epochs required in the sentinel run log')
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--max-hours", type=float, default=200.0)
    parser.add_argument("--workers", type=int, choices=[0, 4], default=0)
    args = parser.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    sentinel = os.path.join(ROOT, args.sentinel)
    tag = args.phase
    log(f"waiting for sentinel: {args.sentinel} (then phase={tag})", tag)

    sentinel_log = os.path.join(os.path.dirname(sentinel), 'log.txt')

    def previous_phase_done():
        """True only when the sentinel run has really finished.

        last.pth alone is not enough: the solver rewrites it every epoch, so
        it exists from the first epoch onwards.
        """
        if not os.path.exists(sentinel):
            return False
        if args.sentinel_epochs <= 0:
            return True
        # ``last.pth`` is written at the end of epoch 0, but ``log.txt`` is only
        # created after the first post-training evaluation.  In the gap between
        # the two, the sentinel exists while the log does not.  Treating that
        # as "done" starts the next phase on the same GPU (observed 2026-12-15:
        # repro2 and gs05 overlapped for 15 h).  Missing log means not done.
        if not os.path.exists(sentinel_log):
            return False
        done = 0
        with open(sentinel_log, 'r', encoding='utf-8', errors='ignore') as handle:
            for line in handle:
                if '"test_coco_eval_bbox"' in line:
                    done += 1
        return done >= args.sentinel_epochs

    started = time.time()
    deadline = started + args.max_hours * 3600
    while not previous_phase_done():
        if time.time() > deadline:
            log(f"TIMEOUT after {args.max_hours} h; phase {tag} NOT started", tag)
            return 1
        elapsed_h = int((time.time() - started) / 3600)
        if elapsed_h != int((time.time() - started - args.poll_seconds) / 3600):
            log(f"still waiting ({args.sentinel}), {elapsed_h} h elapsed", tag)
        time.sleep(args.poll_seconds)

    log(f"sentinel found, GPU is free -> starting phase {tag}", tag)
    cmd = [PY, "-u", "tools/run_queue.py", "--phase", tag, "--workers", str(args.workers)]
    with open(os.path.join(LOG_DIR, f"{tag}_phase.log"), "ab") as handle:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    log(f"phase {tag} finished rc={proc.returncode}", tag)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
