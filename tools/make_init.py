"""Snapshot a config's *initialisation* so a module-swap comparison can start
both models from identical weights.

Why this exists
---------------
Parameter initialisation draws from one global RNG stream, so inserting a
module shifts every draw made after it.  Measured on this repo (same seed):

    V-C2 vs V-LG2   118 of 684 same-shaped tensors get different initial
                    values, including the whole 6-layer decoder and PAN
    V-C3 vs M-C3    133 of 740 differ

So "only the module changed" is false unless the shared tensors are copied
explicitly.  This script writes

    {"model": <state_dict>, "rng": {torch, numpy, python, cuda}}

where the RNG state is captured at exactly the point where training would
start building the criterion / EMA / dataloaders (right after the model is
constructed).  ``tools/train.py --init-from <file> --restore-rng`` puts both
the weights and the data order back, so the reference run and the variant run
differ only in the swapped module.

Usage
-----
    # the reference (control) initialisation
    python tools/make_init.py \
        -c configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml \
        --seed 0 --out output/20pct/inits/V-C2_seed0.pth

    # then train the variant from it
    python tools/train.py \
        -c configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml \
        --seed 0 --use-amp --init-from output/20pct/inits/V-C2_seed0.pth \
        --restore-rng --output-dir output/20pct/controlled/V-LG2ctl_seed0
"""
import argparse
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core import YAMLConfig, yaml_utils
from src.misc import dist_utils


def capture_rng():
    rng = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
    }
    try:
        import numpy
        rng["numpy"] = numpy.random.get_state()
    except ImportError:
        rng["numpy"] = None
    rng["cuda"] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return rng


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("-u", "--update", nargs="+", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--print-rank", type=int, default=0)
    parser.add_argument("--print-method", type=str, default="builtin")
    args = parser.parse_args()

    # Same preamble as tools/train.py so the RNG stream is consumed identically.
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    update_dict = yaml_utils.parse_cli(args.update) if args.update else {}
    update_dict.update({"seed": args.seed, "use_amp": True})

    cfg = YAMLConfig(args.config, **update_dict)
    model = cfg.model  # identical position to BaseSolver._setup

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    payload = {
        "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "rng": capture_rng(),
        "config": args.config,
        "seed": args.seed,
    }
    torch.save(payload, args.out)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"wrote {args.out}")
    print(f"  config : {args.config}")
    print(f"  seed   : {args.seed}")
    print(f"  tensors: {len(payload['model'])}  params: {n_params/1e6:.3f} M")
    return 0


if __name__ == "__main__":
    sys.exit(main())
