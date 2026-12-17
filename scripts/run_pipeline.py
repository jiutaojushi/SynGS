"""Train and evaluate SynGS on WAT, PASLCD, CL-Splats or another temporal scene."""

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path


def commands(args):
    source = args.source_path.absolute()
    images = source / 'images'
    root = Path(__file__).resolve().parent.parent
    if not images.is_dir():
        raise ValueError(f'Missing {images}')
    preset = args.preset
    if preset == 'auto':
        if (images / 't0').is_dir():
            preset = 'folders'
        elif any(d.is_dir() and d.name.startswith('IMG_') for d in images.iterdir()):
            preset = 'wat'
        elif any('_test_' in f.name for f in images.iterdir()):
            preset = 'paslcd'
        elif any('day_0' in f.name for f in images.iterdir()):
            preset = 'clsplat' if source.parent.name == 'clsplat-realworld' else 'days'
        else:
            raise ValueError('Cannot infer the scene layout. Specify --preset or use train_cl.py directly.')
    flags = []
    if preset == 'folders':
        available = 0
        while (images / f't{available}').is_dir():
            available += 1
        if (images / 't0' / 'transforms_train.json').is_file():
            flags.extend(['--white_background', '--disable_dynamic_static_exchange'])
    elif preset == 'wat':
        available = sum(p.is_dir() for p in images.glob('IMG_*'))
        flags.extend(['--split_mode', 'wat', '--eval'])
    elif preset == 'paslcd':
        available = 2
        flags.extend(['--split_mode', 'paslcd'])
    elif preset == 'clsplat':
        available = 2
        for day in range(available):
            if not any(p.is_file() for p in images.glob(f'day_{day}_*')):
                raise ValueError(f'Missing day_{day}_* images in {images}')
    else:
        available = 0
        names = [p.name for p in images.iterdir()]
        while any(re.search(rf'day_{available}(?!\d)', name) for name in names):
            available += 1
    count = available if args.num_timesteps is None else args.num_timesteps
    if not 1 <= count <= available:
        raise ValueError(f'Expected between 1 and {available} time steps for {source}')
    if min(args.t0_iters, args.step_iters) < 1:
        raise ValueError('Iteration counts must be positive')
    total = args.t0_iters + (count - 1) * args.step_iters
    first = args.t0_iters if count > 1 else total + 1
    resolution = args.resolution if args.resolution is not None else (4 if preset == 'paslcd' else 1)

    def folder(index):
        return f'images/t{index}' if preset == 'folders' else 'images'

    steps = []
    for time in range(2, count):
        switch = args.t0_iters + (time - 1) * args.step_iters
        steps.append(dict(detect=switch, switch=switch, images=folder(time),
                          timestep=-1 if preset == 'folders' else time))
    train = [sys.executable, str(root / 'train_cl.py'), '-s', str(source), '-m', str(args.model_path),
             '-i', folder(0), '--images_t1', folder(1), '--timestep', '-1' if preset == 'folders' else '0',
             '--num_timesteps', str(count), '-r', str(resolution), '--iterations', str(total),
             '--change_detection_iter', str(first), '--cl_switch_iter', str(first),
             '--cl_schedule', json.dumps(steps), '--densify_until_iter', str(max(0, total - 3000)),
             '--mask_refine_steps', str(args.mask_refine_steps), '--change_loss_weight', '0.2',
             '--cd_cue', args.cd_cue, '--test_iterations', str(total), *flags]
    if args.compact_output:
        train.append('--compact_output')
    else:
        train.extend(['--checkpoint_iterations', str(total)])
    if args.lightweight:
        train.append('--lightweight')
    if args.use_light_mlp:
        train.append('--use_light_mlp')
    if args.skip_lpips:
        train.append('--skip_lpips')
    if args.start_checkpoint:
        train.extend(['--start_checkpoint', str(args.start_checkpoint)])
    render = [sys.executable, str(root / 'render_time_travel.py'), '-m', str(args.model_path)]
    if preset == 'wat':
        render.extend(['--split', 'test'])
    elif preset in ('paslcd', 'clsplat'):
        render.extend(['--split', 'train'])
    if args.compact_output:
        render.append('--no_ply')
        if preset in ('paslcd', 'clsplat'):
            render.append('--metrics_only')
        elif preset != 'wat':
            render.append('--test_images_only')
    return train, render


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-s', '--source_path', type=Path, required=True)
    parser.add_argument('-m', '--model_path', type=Path, required=True)
    parser.add_argument('--preset', choices=['auto', 'folders', 'wat', 'paslcd', 'clsplat', 'days'], default='auto')
    parser.add_argument('--num_timesteps', type=int, help='Use only the first N time steps')
    parser.add_argument('--t0_iters', type=int, default=15000)
    parser.add_argument('--step_iters', type=int, default=15000)
    parser.add_argument('-r', '--resolution', type=int)
    parser.add_argument('--mask_refine_steps', type=int, default=1000)
    parser.add_argument('--cd_cue', choices=['intersection', 'ssim', 'dino'], default='intersection')
    parser.add_argument('--lightweight', action='store_true')
    parser.add_argument('--compact_output', action='store_true',
                        help='Keep replay snapshots, omit optimizer checkpoints and limit render exports')
    parser.add_argument('--skip_lpips', action='store_true')
    parser.add_argument('--use_light_mlp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--start_checkpoint', type=Path)
    parser.add_argument('--dry_run', '--dry-run', action='store_true', help='Print the commands without writing outputs')
    args = parser.parse_args(argv)
    try:
        stages = commands(args)
    except ValueError as exc:
        parser.error(str(exc))
    for command in stages:
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
