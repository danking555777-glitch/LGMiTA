"""Print the newest valid resume checkpoint and its last_epoch.

Preference order:
  1. last.pth, if it loads and has last_epoch;
  2. the highest-numbered checkpointNNNN.pth that loads, if it is newer than
     last.pth (e.g. last.pth was interrupted while being written).

Output: "<path> <last_epoch>" on stdout, or "NONE -1" on failure.
"""

import glob
import os
import sys

import torch

BASE = "output/mita_exp/stage1_24e_8head_shallow1_r50_20pct"


def load_epoch(path):
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
        epoch = state.get("last_epoch", None)
        return epoch if isinstance(epoch, int) else None
    except Exception:
        return None


def main():
    candidates = []
    last = os.path.join(BASE, "last.pth")
    if os.path.exists(last):
        epoch = load_epoch(last)
        if epoch is not None:
            candidates.append((last, epoch))

    checkpoints = sorted(
        glob.glob(os.path.join(BASE, "checkpoint*.pth")), reverse=True
    )
    for path in checkpoints:
        try:
            number = int(os.path.basename(path)[len("checkpoint"):-len(".pth")])
        except ValueError:
            continue
        if candidates and candidates[0][1] >= number:
            break
        epoch = load_epoch(path)
        if epoch is not None:
            candidates.append((path, epoch))
            break

    if not candidates:
        print("NONE -1")
        return 1

    best_path, best_epoch = max(candidates, key=lambda item: item[1])
    print(f"{best_path} {best_epoch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
