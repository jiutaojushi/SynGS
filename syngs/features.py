#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

"""Pixel and DINOv2 feature comparisons for SynGS."""

import gc
import math
import os
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF


def _option(name, default=''):
    return os.getenv('SYNGS_DINOV2_' + name, os.getenv('FASTGS_DINOV2_' + name, default))


@lru_cache(maxsize=1)
def get_mask_feature_model():
    if _option('ENABLE', '1').lower() not in ('1', 'true', 'yes'):
        return None
    hub = Path(torch.hub.get_dir())
    filename = 'dinov2_vitl14_pretrain.pth'
    path = hub / 'checkpoints' / filename
    if not path.is_file():
        path = Path(__file__).resolve().parents[1] / 'weights' / filename
    path = Path(_option('WEIGHTS') or path).expanduser()
    if not path.is_file():
        print(f'[SynGS] Missing {path}. Set SYNGS_DINOV2_WEIGHTS to the ViT-L/14 weights.')
        return None
    repo = _option('REPO') or next((p.parent for p in sorted(hub.glob('facebookresearch_dinov2_*/hubconf.py'))), None)
    try:
        if repo:
            model = torch.hub.load(str(Path(repo).expanduser()), 'dinov2_vitl14', source='local', pretrained=False)
        elif _option('ALLOW_REMOTE', '0').lower() in ('1', 'true', 'yes'):
            model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14', pretrained=False)
        else:
            print('[SynGS] Set SYNGS_DINOV2_REPO to the local DINOv2 repository or SYNGS_DINOV2_ALLOW_REMOTE=1.')
            return None
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state.get('state_dict', state))
        return model.cuda().eval()
    except (OSError, ImportError, RuntimeError, ValueError, AttributeError) as exc:
        print(f'[SynGS] DINOv2 load failed: {exc}')
        return None


def release_mask_feature_model():
    if get_mask_feature_model.cache_info().currsize:
        get_mask_feature_model.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()


@lru_cache(maxsize=16)
def _window(size, channels, device, dtype):
    kernel = torch.tensor([math.exp(-(x - size // 2) ** 2 / (2 * 1.5 ** 2)) for x in range(size)],
                          dtype=dtype, device=device)
    column = (kernel / kernel.sum()).unsqueeze(1)
    return (column @ column.t()).expand(channels, 1, size, size).contiguous()


def ssim_map(img1, img2, window_size=11, *, lightweight=False):
    """Standard mode averages channels. The lightweight gate uses channel zero."""
    if img1.shape != img2.shape or img1.ndim != 4:
        raise ValueError(f'SSIM inputs must have matching BCHW shapes, got {img1.shape} and {img2.shape}')
    channels = img1.size(1)
    if not lightweight and img1.is_cuda and img1.size(0) == 1 and window_size == 11:
        try:
            from fused_ssim import fused_ssim_
            value = fused_ssim_(img1.contiguous(), img2.contiguous(), padding='same', train=False)
            return value.reshape(-1, *img1.shape[-2:]).mean(dim=0)[None, None]
        except (ImportError, RuntimeError, TypeError):
            pass
    window = _window(window_size, channels, img1.device, img1.dtype)

    def smooth(x):
        return F.conv2d(x, window, padding=window_size // 2, groups=channels)

    mu1, mu2 = smooth(img1), smooth(img2)
    u, v, uv = mu1.square(), mu2.square(), mu1 * mu2
    var1 = smooth(img1 * img1) - u
    var2 = smooth(img2 * img2) - v
    cov = smooth(img1 * img2) - uv
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * uv + c1) * (2 * cov + c2)) / ((u + v + c1) * (var1 + var2 + c2))
    return score if lightweight else score.mean(dim=1, keepdim=True)


def _tokens(model, image):
    outputs = []
    handle = model.blocks[11].register_forward_hook(lambda module, inputs, output: outputs.append(output))
    try:
        model(image)
    finally:
        handle.remove()
    if not outputs:
        return None
    x = outputs[0]
    if isinstance(x, (tuple, list)):
        x = x[0]
    num_registers = getattr(model, 'num_register_tokens', None)
    if num_registers is None:
        registers = getattr(model, 'register_tokens', None)
        num_registers = 0 if registers is None else registers.shape[1]
    start = 1 + int(num_registers)
    return x[:, start:, :] if x is not None and x.ndim == 3 and x.shape[1] > start else None


def blurred_l1(a, b):
    def blur(x):
        return TF.gaussian_blur(x, [3, 3], [1.0, 1.0])
    return (blur(a) - blur(b)).abs().mean(dim=0, keepdim=True)


@torch.no_grad()
def compute_mv3dcd_change_mask(render_ref, query_img, load_size=518, t=0.5, pixel_metric='ssim',
                               l1_thresh=0.1, cue='intersection', *, lightweight=False, ssim_thresh=0.5):
    """Return the change mask and five diagnostic maps on the original image grid."""
    if cue not in ('intersection', 'ssim', 'dino'):
        raise ValueError(f'Unknown cue {cue}')
    model = None
    if cue != 'ssim':
        model = get_mask_feature_model()
        if model is None:
            return (None,) * 6
        patch = getattr(getattr(model, 'patch_embed', None), 'patch_size', 16)
        patch = int(patch[0] if isinstance(patch, (tuple, list)) else patch)
        load_size = max(patch, int(load_size) // patch * patch)
    height, width = render_ref.shape[-2:]
    resize = transforms.Resize((load_size, load_size), interpolation=transforms.InterpolationMode.BILINEAR)
    ref = resize(render_ref[None]).clamp(0, 1)
    query = resize(query_img[None]).clamp(0, 1)
    ref = transforms.GaussianBlur(3, sigma=(0.1, 2.0))(ref[0])[None]

    def upsample(x):
        return F.interpolate(x, size=(height, width), mode='bicubic', align_corners=False)[:, 0]

    if cue == 'dino':
        pixel = render_ref.new_ones(1, height, width)
    elif pixel_metric == 'l1' and cue != 'ssim':
        pixel = (blurred_l1(render_ref, query_img) > l1_thresh).float()
    else:
        similarity = upsample(ssim_map(ref, query, lightweight=lightweight)[:, :1])
        if cue == 'ssim':
            error = (1.0 - similarity).clamp(0, 1)
            binary = (error > 1.0 - ssim_thresh).float()
            return binary, error, binary, error, error, binary
        if pixel_metric == 'weighted':
            l1 = (blurred_l1(render_ref, query_img) / 0.2).clamp(0, 1)
            pixel = (0.8 * l1 + 0.2 * (1.0 - similarity).clamp(0, 1) > 0.5).float()
        else:
            pixel = (similarity < ssim_thresh).float()

    a, b = _tokens(model, ref), _tokens(model, query)
    if a is None or b is None:
        return (None,) * 6
    grid = math.isqrt(a.shape[1])
    a, b = a[:, :grid ** 2], b[:, :grid ** 2]

    def normalize(x):
        image = upsample(x.reshape(1, 1, grid, grid))
        lo, hi = image.min(), image.max()
        return (image - lo) / (hi - lo) if hi > lo else torch.zeros_like(image)

    diff = normalize((a - b).abs().sum(dim=-1))
    keep = (diff > t).float()
    return tuple(x[0] for x in (keep * pixel, diff, pixel, normalize(a.norm(dim=-1)), normalize(b.norm(dim=-1)), keep))


def change_mask(render, target, opt, *, reverse=False):
    if reverse and opt.reverse_detect_l1_only:
        return (blurred_l1(render, target) > opt.cd_l1_thresh).float()
    mask = compute_mv3dcd_change_mask(render, target, pixel_metric='l1' if reverse else 'ssim',
                                      cue='intersection' if reverse else opt.cd_cue, t=opt.cd_dino_thresh,
                                      l1_thresh=opt.cd_l1_thresh, ssim_thresh=opt.cd_ssim_thresh,
                                      lightweight=opt.lightweight)[0]
    if mask is None:
        if not reverse and (not opt.lightweight or opt.cd_cue == 'dino'):
            raise RuntimeError('Initial detection needs DINOv2. Check its weights and repository, or select --cd_cue ssim.')
        # The original missing-feature fallback uses full-resolution channel-averaged SSIM.
        import warnings
        warnings.warn('DINOv2 features unavailable. Falling back to full-resolution SSIM.', RuntimeWarning)
        blurred = TF.gaussian_blur(render, [3, 3], [1.0, 1.0])
        mask = (1.0 - ssim_map(blurred[None], target[None])[0, 0] > 1.0 - opt.cd_ssim_thresh).float()
    return mask.reshape(1, *render.shape[-2:])
