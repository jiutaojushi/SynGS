"""View selection, Gaussian voting, mask training and bidirectional refinement."""

import random
from contextlib import contextmanager

import numpy as np
import torch
from tqdm import tqdm

from arguments import extra_mask_thresholds
from gaussian_renderer import render_fastgs
from .features import change_mask
from .rendering import save_json, save_view, similarity


def coverage_cutoff(coverage):
    if len(coverage) < 4:
        return 0.0
    low, high = np.percentile(list(coverage.values()), [25, 75])
    return low - 1.5 * (high - low)


@torch.no_grad()
def _alpha(cam, model, pipe, mult, color=None):
    bg = model.get_xyz.new_zeros(3)
    kwargs = {} if color is None else {'override_color': color}
    black = render_fastgs(cam, model, pipe, bg, mult, **kwargs)['render']
    white = render_fastgs(cam, model, pipe, torch.ones_like(bg), mult, **kwargs)['render']
    return (1 - (white - black)).mean(0, keepdim=True).clamp(0, 1)


@contextmanager
def _temporary_opacity(model, snapshot):
    if snapshot is None or snapshot.shape != model._opacity.shape:
        yield False
        return
    with torch.no_grad():
        current = model._opacity.detach().clone()
        try:
            model._opacity.copy_(snapshot)
            yield True
        finally:
            model._opacity.copy_(current)


@torch.no_grad()
def detect(cameras, model, pipe, bg, opt, directory, *, references=None, candidates=None, override_used=False):
    """Compare uncorrected renders with target RGB or previous-stage renders."""
    masks, coverage = {}, {}
    reverse = references is not None
    # Initial detection uses scene colors. Both re-detections measure coverage with unit colors.
    color = torch.ones_like(model.get_xyz) if reverse else None
    for cam in tqdm(cameras, desc=directory.name, disable=opt.quiet):
        name = cam.image_name
        if reverse and name not in references:
            continue
        target = (references[name] if reverse else cam.original_image).to(bg.device)
        image = render_fastgs(cam, model, pipe, bg, opt.mult)['render']
        alpha = _alpha(cam, model, pipe, opt.mult, color)
        mask = change_mask(image, target, opt, reverse=reverse) * (alpha > opt.cd_alpha_thresh)
        coverage[name] = alpha.mean().item()
        masks[name] = mask.bool().cpu()
        if opt.save_initial_masks and not reverse:
            save_view(directory / 'initial_masks_all_views', name, mask)
        if opt.save_intermediate:
            save_view(directory, name + '_nomlp_render', image)
            save_view(directory, name + ('_cached_ref' if reverse else '_gt'), target)
            save_view(directory, name + ('_refine_mask' if reverse else '_mask'), mask)
    threshold = coverage_cutoff(coverage)
    kept = {name: mask for name, mask in masks.items() if coverage[name] >= threshold}
    report = dict(alpha=coverage, cutoff=threshold, kept=list(kept),
                  skipped=[name for name in masks if name not in kept], opacity_override=override_used)
    if candidates is not None:
        report.update(candidates=[cam.image_name for cam in candidates],
                      voters=[cam.image_name for cam in candidates if cam.image_name in kept],
                      vote_threshold=_vote_threshold(candidates, opt))
    save_json(directory / 'views.json', report)
    print(f'[SynGS] {directory.name} kept {len(kept)}/{len(cameras)} views')
    return kept


def _vote_threshold(candidates, opt):
    return 0. if opt.cd_voting == 'any' else max(1., len(candidates) * opt.vote_ratio)


@torch.no_grad()
def vote(candidates, masks, model, pipe, bg, opt):
    """Filtered candidates leave empty seats and still count toward the threshold."""
    counts = None
    for cam in candidates:
        mask = masks.get(cam.image_name)
        if mask is None:
            continue
        metric = mask[0].to(device=bg.device, dtype=torch.int32).contiguous()
        result = render_fastgs(cam, model, pipe, bg, opt.mult, get_flag=True, metric_map=metric)
        contribution = result['accum_metric_counts'].reshape(-1)
        counts = contribution.clone() if counts is None else counts + contribution
    if counts is None:
        return model.get_xyz.new_zeros(len(model.get_xyz), dtype=torch.bool)
    return counts <= _vote_threshold(candidates, opt)


@torch.no_grad()
def detect_and_vote(cameras, model, pipe, bg, opt, directory, *, masks=None):
    # The CPU torch draw precedes DINO initialization and randomized image blur.
    candidates = cameras
    if len(cameras) > opt.detection_views:
        indices = torch.randperm(len(cameras))[:opt.detection_views]
        candidates = [cameras[i] for i in indices]
    if masks is None:
        masks = detect(cameras, model, pipe, bg, opt, directory, candidates=candidates)
    static = vote(candidates, masks, model, pipe, bg, opt)
    model._mask_logit[static] = -3.
    return masks, static


def render_probability(camera, model, pipe, mult, dynamic=None):
    if dynamic is None:
        dynamic = ~model.freeze_mask
    color = model._mask_logit.sigmoid().repeat(1, 3)
    result = render_fastgs(camera, model, pipe, color.new_zeros(3), mult,
                           override_color=color, grad_mask_geom=dynamic.byte())
    return result['render'].mean(0, keepdim=True)


def mask_loss(camera, target, model, pipe, opt, *, refine=False, dynamic=None):
    mask = render_probability(camera, model, pipe, opt.mult, dynamic).clamp(1e-6, 1 - 1e-6)
    dssim = 1 - similarity(mask.repeat(3, 1, 1), target.repeat(3, 1, 1))
    loss = (mask - target).abs().mean() + (opt.mask_refine_dssim_weight if refine else 1.) * dssim
    if opt.mask_bin_reg > 0:
        p = model._mask_logit.sigmoid()
        loss = loss + opt.mask_bin_reg * (p * (1 - p)).mean()
    return loss


@torch.no_grad()
def reclassify(model, time, outlier_k=2., max_ratio=0.01, *, demote_k=None, min_std=1.):
    """Use the upper tail of static logits and lower tail of the updated dynamic group."""
    logits = model._mask_logit[:, 0]
    dynamic = time * 10 + 1

    def outliers(group, sign, k):
        indices = torch.where(group)[0]
        if len(indices) <= 10:
            return indices[:0]
        values = sign * logits[indices]
        std = values.std()
        if std <= min_std:
            return indices[:0]
        unusual = values > values.mean() + k * std
        limit = max(1, int(len(indices) * max_ratio))
        candidates = indices[unusual]
        if len(candidates) > limit:
            candidates = candidates[values[unusual].argsort(descending=True)[:limit]]
        return candidates

    promoted = outliers((model.comp_id == 0) & model.freeze_mask, 1, outlier_k)
    model.freeze_mask[promoted] = False
    model.comp_id[promoted] = dynamic
    demoted = outliers((model.comp_id == dynamic) & ~model.freeze_mask, -1,
                       outlier_k if demote_k is None else demote_k)
    model.freeze_mask[demoted] = True
    model.comp_id[demoted] = 0
    model._mask_logit[demoted] = -3.
    if model.base_id is not None:
        model.base_id[promoted] = -1
    return len(promoted), len(demoted)


@torch.no_grad()
def _refine_targets(model, pipe, opt, targets):
    # Recompute coverage after restoring the live opacity. Geometry stays fixed during refinement.
    color = torch.ones_like(model.get_xyz)
    gated = {}
    for cam, target in targets:
        if cam.image_name not in gated:
            visible = _alpha(cam, model, pipe, opt.mult, color) > opt.cd_alpha_thresh
            gated[cam.image_name] = target.cpu() * visible.cpu()
    return [(cam, gated[cam.image_name]) for cam, _ in targets]


def refine(model, pipe, opt, targets):
    if not targets or opt.mask_refine_steps <= 0 or not (~model.freeze_mask).any():
        return
    targets = _refine_targets(model, pipe, opt, targets)
    logits = model._mask_logit
    optimizer = torch.optim.Adam([logits], lr=opt.mask_refine_lr)
    for _ in tqdm(range(opt.mask_refine_steps), desc='Refine mask', disable=opt.quiet):
        cam, target = random.choice(targets)
        loss = mask_loss(cam, target.to(logits.device, dtype=logits.dtype), model, pipe, opt, refine=True)
        optimizer.zero_grad(set_to_none=True)
        logits.grad, = torch.autograd.grad(loss, (logits,))
        optimizer.step()


def finish_masks(model, pipe, bg, opt, root, time, previous, current, cache, *, opacity_override=None):
    label = f't{time-1}_to_t{time}'
    if opt.mask_refine_steps > 0:
        folder = root / 'change_detection_vis'
        with _temporary_opacity(model, opacity_override) as applied:
            reverse = detect(previous, model, pipe, bg, opt, folder / f'reverse_{label}',
                             references=cache['end'], override_used=applied)
        # Cross renders follow dataset order. Refine samples follow the shuffled training order.
        if cache['cross']:
            by_name = {cam.image_name: cam for cam in current}
            cameras = [by_name[name] for name in cache['cross']]
            forward = detect(cameras, model, pipe, bg, opt, folder / f'forward_redetect_{label}',
                             references=cache['cross'])
        else:
            forward = cache['masks']
        # The first match wins in FastGS, including the initial-mask fallback on empty reverse.
        masks = {**forward, **(reverse or cache['masks'])}
        targets = [(cam, masks[cam.image_name]) for cam in previous + current if cam.image_name in masks]
        refine(model, pipe, opt, targets)
    if not (~model.freeze_mask).any():
        return
    extras = extra_mask_thresholds(opt)
    with torch.no_grad():
        for index, cameras in ((time - 1, previous), (time, current)):
            if opt.compact_output and index != time:
                continue
            directory = root / 'change_masks' / label / f't{index}_poses'
            for cam in cameras:
                probability = render_probability(cam, model, pipe, opt.mult).clamp(0, 1)
                save_view(directory, cam.image_name, (probability > opt.mask_bin_thresh).float())
                for threshold in extras:
                    extra = directory.with_name(f'{directory.name}_thr_{threshold}')
                    save_view(extra, cam.image_name, (probability > threshold).float())
