"""Render a SynGS run and its recorded history with the original camera splits."""

import argparse
import json
from pathlib import Path


def render_history(root, *, device='cuda', source_path=None, time_idx=None, iteration=-1,
                   resolution=None, data_device=None, skip_lpips=False, quiet=False,
                   use_light_mlp=None, mult=None, export_ply=True, metrics_only=False, test_images_only=False,
                   split=None):
    import torch
    from scene import GaussianModel
    from syngs.history import compose, load_light
    from syngs.rendering import evaluate, save_json
    from syngs.views import stage_views

    root = Path(root)
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    dataset = argparse.Namespace(**config['dataset'])
    pipe = argparse.Namespace(**config['pipeline'])
    opt = config['optimization']
    schedule = config['schedule']
    if source_path is not None:
        dataset.source_path = str(Path(source_path).resolve())
    if resolution is not None:
        dataset.resolution = resolution
    if data_device is not None:
        dataset.data_device = data_device
    if use_light_mlp is None:
        use_light_mlp = opt['use_light_mlp']
    if mult is None:
        mult = opt['mult']
    end = opt['iterations']
    if iteration == -1:
        iteration = end
    if not 1 <= iteration <= end:
        raise ValueError(f'Iteration must be between 1 and {end}')
    current = sum(step['switch'] < iteration for step in schedule)
    last = current if time_idx is None else time_idx
    if not 0 <= last <= current:
        raise ValueError(f'At iteration {iteration} the available stages are T0 through T{current}')
    background = torch.full((3,), float(dataset.white_background), device=device)
    summary = {}
    for time in range(last + 1):
        light_state = None
        if time == current and iteration < end:
            # An unfinished stage has no immutable snapshot yet. Its partition and
            # lighting are those of the requested checkpoint, even if training continued.
            path = root / f'chkpnt{iteration}.pth'
            if not path.is_file():
                raise FileNotFoundError(f'Intermediate rendering requires {path}')
            params, saved_iter, state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
            if saved_iter != iteration or state['current_time'] != time:
                raise ValueError(f'Unexpected checkpoint metadata in {path}')
            model = GaussianModel(dataset.sh_degree, opt['optimizer_type'])
            model.restore(params, argparse.Namespace(**opt))
            model.optimizer = model.shoptimizer = None
            for name in ('_xyz', '_features_dc', '_features_rest', '_opacity', '_rotation', '_scaling',
                         '_mask_logit', 'freeze_mask', 'comp_id'):
                tensor = getattr(model, name)
                if tensor is not None:
                    setattr(model, name, tensor.detach().to(device))
            light_state = state.get('light')
            del params, state
        else:
            model = compose(root, time, dataset.sh_degree, device)
        light = load_light(root, time, device, light_state) if use_light_mlp else None
        train, test = stage_views(dataset, schedule, time)
        if split == 'test' and not test:
            raise ValueError(f'T{time} has no held-out test views')
        historical = time != last
        folder = f't{time}_reconstructed' if historical else f't{time}_render'
        if historical and export_ply and not metrics_only:
            model.save_ply(root / 'replay_ply' / f'replay_t{time}.ply')
        for view_split, cameras in (('train', train), ('test', test)):
            if not cameras or (split is not None and split != view_split):
                continue
            separate = not historical or bool(test)
            label = f'{folder}_{view_split}' if separate else folder
            save_images = not metrics_only and (not test_images_only or view_split == 'test')
            output = root / folder / (view_split if separate else '') / f'ours_{iteration}' if save_images else None
            summary[label] = evaluate(cameras, model, pipe, background, mult, label=label,
                                      light=light, output=output, skip_lpips=skip_lpips or opt['skip_lpips'],
                                      quiet=quiet, per_view=metrics_only)
        del model, light, train, test, cameras
    save_json(root / 'render_metrics_summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-m', '--model_path', required=True, type=Path)
    parser.add_argument('-s', '--source_path', help='Override the recorded data location')
    parser.add_argument('-r', '--resolution', type=int)
    parser.add_argument('--data_device')
    parser.add_argument('--iteration', type=int, default=-1, help='Final iteration or a saved checkpoint')
    parser.add_argument('--time_idx', type=int, help='Render through this stage, inclusive')
    parser.add_argument('--mult', type=float)
    parser.add_argument('--use_light_mlp', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--skip_lpips', action='store_true')
    parser.add_argument('--no_ply', dest='export_ply', action='store_false')
    parser.add_argument('--split', choices=('train', 'test'), help='Evaluate only the requested camera split')
    parser.add_argument('--metrics_only', action='store_true',
                        help='Evaluate cameras without exporting RGB, GT or replay PLY copies')
    parser.add_argument('--test_images_only', action='store_true',
                        help='Export RGB and GT only for held-out views')
    parser.add_argument('--quiet', action='store_true')
    args = vars(parser.parse_args(argv))
    root = args.pop('model_path')
    if not (root / 'config.json').is_file():
        parser.error(f'Missing training configuration at {root / "config.json"}')
    import torch
    if not torch.cuda.is_available():
        parser.error('SynGS rendering requires a CUDA device and a working NVIDIA driver')
    render_history(root, **args)


if __name__ == '__main__':
    main()
