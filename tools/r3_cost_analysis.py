"""Training cost of the R3 configurations, measured from their own logs.

The logs record per-iteration wall time, so these are real end-to-end numbers
under identical conditions (same card, same batch, same data pipeline), not
estimates.  Four configurations:

    V-C3   attention only at P5 (vanilla)          -- the RT-DETR default
    R3-A   P4 + P5, both vanilla                   -- expensive global context
    R3-B   P4 = MiTA, P5 = vanilla                 -- the proposal
    R3-C   P4 + P5, both MiTA                      -- double MiTA
"""
import json
import os
import re
import statistics as st
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LOGS = os.path.join("output", "20pct", "logs")

RUNS = [
    ("V-C3  (P5 only)", "V-C3.log"),
    ("R3-A  (P4+P5 vanilla)", "R3-A.log"),
    ("R3-B  (P4=MiTA)", "R3-B.log"),
    ("R3-C  (P4+P5 MiTA)", "R3-C.log"),
]

# model-level arithmetic: full RT-DETR-R50 at 640 input
BASE_GMACS = 68.0
D_MODEL = 256


def attn_gmacs(n_tokens, kind):
    """Attention-only multiply-accumulates for one encoder layer."""
    n, d = n_tokens, D_MODEL
    qkv = n * d * 3 * d
    proj = n * d * d
    if kind == "vanilla":
        return (qkv + proj + 2 * n * n * d) / 1e9
    # MiTA with M = 25 landmarks, K = 16 top-k
    m, k = 25, 16
    extra = 4 * m * n * d + 2 * n * k * d
    return (qkv + proj + extra) / 1e9


def iter_times(logfile):
    """Median and mean seconds/iteration, plus the epoch-0 tail."""
    path = os.path.join(LOGS, logfile)
    if not os.path.exists(path):
        return None
    times = []
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            m = re.search(r"time: ([\d.]+)\s+data: ([\d.]+)", line)
            if m:
                times.append((float(m.group(1)), float(m.group(2))))
    if not times:
        return None
    t = [x[0] for x in times]
    d = [x[1] for x in times]
    return {
        "n": len(times),
        "median": st.median(t),
        "mean": st.mean(t),
        "data": st.median(d),
        "epoch0": times[0][0] if times else None,
    }


def main():
    print("=" * 84)
    print("一、训练速度（从各 run 自己的日志实测，同卡同 batch 同数据管线）")
    print("=" * 84)
    print(f"{'配置':26s}{'样本数':>7s}{'中位 s/it':>11s}{'均值 s/it':>11s}"
          f"{'相对 V-C3':>11s}{'data 占比':>10s}")
    base = None
    rows = []
    for label, logfile in RUNS:
        info = iter_times(logfile)
        if not info:
            print(f"{label:26s}{'无日志':>7s}")
            continue
        frac = info["data"] / info["median"] * 100 if info["median"] else 0
        if base is None:
            base = info["median"]
            rel = "1.000x"
        else:
            rel = f"{info['median']/base:.3f}x"
        print(f"{label:26s}{info['n']:7d}{info['median']:11.4f}{info['mean']:11.4f}"
              f"{rel:>11s}{frac:10.1f}%")
        rows.append((label, info["median"], rel))

    print()
    print("=" * 84)
    print("二、理论算力（注意力部分，640 输入）")
    print("=" * 84)
    n5 = (640 // 32) ** 2   # 400 tokens
    n4 = (640 // 16) ** 2   # 1600 tokens
    print(f"  P5 token = {n5}   P4 token = {n4}")
    print()
    print(f"{'配置':26s}{'注意力 GMACs':>14s}{'占 68 GMAC 基线':>16s}{'相对 V-C3':>12s}")
    configs = [
        ("V-C3  (P5 only)", [("vanilla", n5)]),
        ("R3-A  (P4+P5 vanilla)", [("vanilla", n5), ("vanilla", n4)]),
        ("R3-B  (P4=MiTA)", [("vanilla", n5), ("mita", n4)]),
        ("R3-C  (P4+P5 MiTA)", [("mita", n5), ("mita", n4)]),
    ]
    vc3_total = None
    for label, parts in configs:
        total = sum(attn_gmacs(n, k) for k, n in parts)
        if vc3_total is None:
            vc3_total = total
        pct = total / BASE_GMACS * 100
        rel = total / vc3_total
        print(f"{label:26s}{total:14.3f}{pct:15.2f}%{rel:11.1f}x")

    print()
    print("=" * 84)
    print("三、读数")
    print("=" * 84)
    print("  640 输入下，P4 的全注意力只占全模型约 1.9%，训练时间几乎不变；")
    print("  所以 640 上 MiTA 的算力优势无从体现 —— 因为 vanilla 本来就便宜。")
    print("  差距要到 1280（P4 占 7.7%）和 P3（占 126%）才会拉开。")


if __name__ == "__main__":
    main()
