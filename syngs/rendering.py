"""Shared appearance correction, rendering and per-view evaluation."""

import json
from pathlib import Path
from time import perf_counter

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from lpipsPyTorch import LPIPS, lpips
from utils.image_utils import psnr
from .features import ssim_map


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def save_view(directory, name, image):
    if Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError(f'Invalid image name {name!r}')
    path = directory / f'{name}.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(image, path)


def similarity(a, b):
    left, right = a[None].contiguous(), b[None].contiguous()
    if left.is_cuda:
        from fused_ssim import fused_ssim
        return fused_ssim(left, right, train=torch.is_grad_enabled())
    return ssim_map(left, right).mean()


def light_corrections(model, camera, light, static=None):
    if static is None:
        static = model.freeze_mask
    if light is None or static is None or not static.any():
        return {}
    xyz = model.get_xyz[static]
    direction = xyz - camera.camera_center.to(xyz.device)
    direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
    dc, opacity = light(xyz, direction)
    # The mask loss alone trains this gate. RGB gradients still reach both MLP heads.
    weight = 1 - model._mask_logit.detach()[static].sigmoid()
    full_dc = torch.zeros_like(model.get_features_dc)
    full_opacity = torch.zeros_like(model._opacity)
    full_dc[static] = (dc * weight).unsqueeze(1)
    full_opacity[static] = opacity * weight
    return dict(sh_correction=full_dc, opacity_correction=full_opacity)


@torch.no_grad()
def evaluate(cameras, model, pipe, bg, mult, *, label, light=None, output=None, cache=None,
             skip_lpips=False, metrics=True, quiet=False, per_view=False, training_metrics=False):
    """Cache uses camera names. Replay exports also include numbered renders and GT."""
    from gaussian_renderer import render_fastgs

    if not cameras:
        return {}
    # FastGS instantiates VGG per training view. These CPU draws affect subsequent
    # pruning and mask blur. Additional SynGS validation must not consume draws.
    criterion = None
    if metrics and not skip_lpips and not training_metrics:
        with torch.random.fork_rng(devices=[]):
            criterion = LPIPS('vgg').to(bg.device).eval()
    totals = {'psnr': 0., 'ssim': 0.}
    if not skip_lpips:
        totals['lpips'] = 0.
    frames = {}
    elapsed = 0.
    for index, camera in enumerate(tqdm(cameras, desc=label, disable=quiet)):
        if bg.is_cuda:
            torch.cuda.synchronize(bg.device)
        start = perf_counter()
        correction = light_corrections(model, camera, light)
        rgb = render_fastgs(camera, model, pipe, bg, mult, **correction)['render'].clamp(0, 1)
        if bg.is_cuda:
            torch.cuda.synchronize(bg.device)
        elapsed += perf_counter() - start
        del correction
        target = camera.original_image.to(bg.device).clamp(0, 1)
        if cache is not None:
            cache[camera.image_name] = rgb.cpu()
        if output is not None:
            name = camera.image_name if cache is not None else f'{index:05d}'
            save_view(output / 'renders', name, rgb)
            if cache is None:
                save_view(output / 'gt', name, target)
        if metrics:
            scores = dict(psnr=psnr(rgb, target).mean().item(), ssim=similarity(rgb, target).item())
            if training_metrics and not skip_lpips:
                scores['lpips'] = lpips(rgb, target, net_type='vgg').item()
            elif criterion is not None:
                scores['lpips'] = criterion(rgb[None], target[None]).item()
            for key, value in scores.items():
                totals[key] += value
            if per_view:
                if camera.image_name in frames:
                    raise ValueError(f'Duplicate camera in {label}: {camera.image_name}')
                frames[camera.image_name] = scores
    if not metrics:
        return {}
    count = len(cameras)
    result = dict(num_frames=count, total_time=elapsed, fps=count / max(1e-9, elapsed))
    result.update({key: value / count for key, value in totals.items()})
    if cache is not None:
        for key in totals:
            result['mean_' + key] = result.pop(key)
    if not quiet:
        print(f'[{label}] {result}')
    if per_view:
        result['per_view'] = frames
    if output is not None:
        save_json(output / 'metrics.json', result)
    return result
