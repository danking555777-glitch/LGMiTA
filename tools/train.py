"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import os 
import sys 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse

import torch

from src.misc import dist_utils
from src.core import YAMLConfig, yaml_utils
from src.solver import TASKS


def load_shared_init(cfg, init_path, restore_rng=False, verbose=True):
    """Copy a reference initialisation into ``cfg``'s model.

    Two configs that differ by one module do **not** start from the same
    weights even under the same ``--seed``: parameter initialisation draws
    from one global RNG stream, so inserting a module shifts every draw made
    after it.  This loads every tensor whose name and shape match the
    reference file and leaves only the genuinely new modules randomly
    initialised, which is what a "the module is the only variable"
    comparison requires.

    Returns ``(copied, kept_random)`` tensor counts.
    """
    model = cfg.model  # force construction now; the solver would do this first anyway
    ref = torch.load(init_path, map_location='cpu', weights_only=False)
    ref_state = ref.get('model', ref)

    own = model.state_dict()
    matched = {
        name: tensor
        for name, tensor in ref_state.items()
        if name in own and own[name].shape == tensor.shape
    }
    model.load_state_dict(matched, strict=False)

    copied = len(matched)
    kept_random = len([n for n in own if n not in matched])
    if verbose:
        print(f'[init-from] {init_path}: copied {copied} tensors, '
              f'left {kept_random} randomly initialised')

    if restore_rng:
        rng = ref.get('rng')
        if rng is None:
            print('[init-from] WARNING: --restore-rng requested but the file '
                  'has no RNG state')
        else:
            torch.set_rng_state(rng['torch'])
            if rng.get('numpy') is not None:
                import numpy
                numpy.random.set_state(rng['numpy'])
            if rng.get('python') is not None:
                import random
                random.setstate(rng['python'])
            if rng.get('cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng['cuda'])
            if verbose:
                print('[init-from] RNG state restored (data order now matches '
                      'the reference run)')
    return copied, kept_random


def main(args, ) -> None:
    """main
    """
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items() \
        if k not in ['update', 'init_from', 'restore_rng'] and v is not None})

    cfg = YAMLConfig(args.config, **update_dict)
    print('cfg: ', cfg.__dict__)

    if args.init_from:
        load_shared_init(cfg, args.init_from, restore_rng=args.restore_rng)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    
    if args.test_only:
        solver.val()
    else:
        solver.fit()

    dist_utils.cleanup()
    

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    
    # priority 0
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('-r', '--resume', type=str, help='resume from checkpoint')
    parser.add_argument('-t', '--tuning', type=str, help='tuning from checkpoint')
    parser.add_argument('-d', '--device', type=str, help='device',)
    parser.add_argument('--seed', type=int, help='exp reproducibility')
    parser.add_argument('--use-amp', action='store_true', help='auto mixed precision training')
    parser.add_argument('--output-dir', type=str, help='output directoy')
    parser.add_argument('--summary-dir', type=str, help='tensorboard summry')
    parser.add_argument('--test-only', action='store_true', default=False,)
    parser.add_argument(
        '--init-from', type=str, default=None,
        help='initialise shared tensors from a reference init file produced by '
             'tools/make_init.py (keeps the confound out of module-swap '
             'comparisons; see docs/analysis_review.md)')
    parser.add_argument(
        '--restore-rng', action='store_true', default=False,
        help='with --init-from, also restore the RNG state saved in that file '
             'so the data order matches the reference run')

    # priority 1
    parser.add_argument('-u', '--update', nargs='+', help='update yaml config')

    # env
    parser.add_argument('--print-method', type=str, default='builtin', help='print method')
    parser.add_argument('--print-rank', type=int, default=0, help='print rank id')

    parser.add_argument('--local-rank', type=int, help='local rank id')
    args = parser.parse_args()

    main(args)
