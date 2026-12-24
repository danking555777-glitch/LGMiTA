"""Verify the annealed LR schedules produce the intended trajectory.

Checks, for each (epoch total, milestone list), the learning rate at every epoch
after the 2000-iteration warmup.  This is a config check, not a training run.
"""
import sys

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import MultiStepLR

SCHEDULES = [
    ("16e", [11, 14]),
    ("24e", [16, 21]),
    ("36e", [24, 32]),
    ("72e", [48, 64]),
]

BASE_LR = 1e-4


def main():
    print(f"基准学习率 = {BASE_LR}, gamma = 0.1")
    print("（warmup 2000 iters 结束后，MultiStepLR 每 epoch step 一次）")
    print()
    for label, milestones in SCHEDULES:
        total = int(label[:-1])
        param = torch.nn.Parameter(torch.zeros(1))
        opt = AdamW([param], lr=BASE_LR)
        sched = MultiStepLR(opt, milestones=milestones, gamma=0.1)
        lrs = []
        for epoch in range(total):
            lrs.append(opt.param_groups[0]["lr"])
            sched.step()
        # compress into runs of constant LR
        runs = []
        start = 0
        for i in range(1, len(lrs) + 1):
            if i == len(lrs) or lrs[i] != lrs[start]:
                runs.append((start, i - 1, lrs[start]))
                start = i
        desc = ", ".join(
            f"ep{a}-{b}: {lr:.1e}" for a, b, lr in runs
        )
        print(f"{label:5s} milestones={milestones}")
        print(f"      {desc}")
        print(f"      末端 LR = {lrs[-1]:.1e}  (相对初值 {lrs[-1]/BASE_LR*100:.2f}%)")
        print()


if __name__ == "__main__":
    main()
