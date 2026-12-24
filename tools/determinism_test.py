"""Is the run-to-run noise caused by CUDA non-determinism? A one-step test.

Method
    Build the model from a fixed seed, snapshot the weights, run exactly one
    optimiser step, and compare the new weights against a second run started
    from the identical snapshot.  If the two differ, the divergence exists at
    the level of a single step and can be attributed to non-deterministic
    kernels; if they match, the noise must come from somewhere else (data
    ordering, EMA, evaluation).

    Run twice, once with deterministic kernels enabled and once without, to see
    whether the flag removes the divergence and what it costs in time.

Usage
    python tools/determinism_test.py                 # default kernels
    python tools/determinism_test.py --deterministic # deterministic kernels
"""
import argparse
import os
import statistics
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.core import YAMLConfig


def build(seed, size=640):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = YAMLConfig("configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml")
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    model = cfg.model.cuda().train()
    return model


def one_step(model, opt, batch, seed):
    """Deterministic single step: reset RNG, forward, backward, update."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    x = torch.randn(batch, 3, 640, 640, device="cuda")
    targets = [{
        "labels": torch.tensor([1, 2], device="cuda"),
        "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], device="cuda"),
    } for _ in range(batch)]
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(x, targets)
        loss = sum(v.float().mean() for v in out.values() if torch.is_tensor(v))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    del x, out
    return float(loss.detach())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warn-only", action="store_true")
    args = parser.parse_args()

    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=args.warn_only)
        print("模式: 确定性（cudnn.deterministic=True, use_deterministic_algorithms=True）")
    else:
        print("模式: 默认（非确定性 kernel）")

    torch.cuda.init()
    print(f"device = {torch.cuda.get_device_name(0)}")

    results = []
    times = []
    for trial in range(2):
        model = build(seed=0)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        t0 = time.time()
        for step in range(args.steps):
            loss = one_step(model, opt, batch=2, seed=1000 + step)
        times.append(time.time() - t0)
        state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
        results.append((state, loss))
        del model, opt
        torch.cuda.empty_cache()

    (s0, l0), (s1, l1) = results
    print()
    print(f"两轮的最终 loss: {l0:.8f}  vs  {l1:.8f}   差 {abs(l0-l1):.2e}")
    print()
    print("权重差异统计（{steps} 步之后）:".format(steps=args.steps))
    max_abs = 0.0
    n_diff = 0
    for k in s0:
        if k not in s1:
            continue
        d = (s0[k] - s1[k]).abs()
        m = d.max().item()
        if m > 0:
            n_diff += 1
            max_abs = max(max_abs, m)
    print(f"  不同的张量数: {n_diff} / {len(s0)}")
    print(f"  最大绝对差异: {max_abs:.3e}")
    print(f"  逐位一致: {'是 [OK]' if n_diff == 0 else '否 [FAIL]'}")
    print()
    print(f"耗时: 第1轮 {times[0]:.2f}s  第2轮 {times[1]:.2f}s")


if __name__ == "__main__":
    main()
