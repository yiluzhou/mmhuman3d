import argparse
import os
import os.path as osp
import sys

import mmengine
from mmengine.config import Config, DictAction
from mmengine.runner import Runner


def use_expandable_segments():
    """Let PyTorch's CUDA allocator grow and shrink its memory segments, which
    keeps the reserved memory close to what is allocated.

    Values in ``PYTORCH_CUDA_ALLOC_CONF`` or ``PYTORCH_ALLOC_CONF`` take
    precedence (``expandable_segments:False`` restores the default allocator).
    Linux only; must run before CUDA memory is allocated.
    """
    names = ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF',
             'PYTORCH_HIP_ALLOC_CONF')
    if sys.platform.startswith('linux') and not any(n in os.environ
                                                    for n in names):
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def parse_args():
    parser = argparse.ArgumentParser(description='mmhuman3d test model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--work-dir', help='the dir to save logs and evaluation results')
    parser.add_argument('--out', help='output result file (json, yaml or pkl)')
    parser.add_argument(
        '--metrics',
        type=str,
        nargs='+',
        help='evaluation metrics, e.g. "mpjpe pa-mpjpe"; by default those of '
        'the config')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    # `torchrun` passes the rank in LOCAL_RANK, older launchers as an argument
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def main():
    use_expandable_segments()
    args = parse_args()

    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
    cfg.load_from = args.checkpoint
    if args.metrics is not None:
        cfg.test_evaluator.metric = args.metrics

    runner = Runner.from_cfg(cfg)
    results = runner.test()
    if args.out and runner.rank == 0:
        print(f'\nwriting results to {args.out}')
        mmengine.dump(results, args.out)


if __name__ == '__main__':
    main()
