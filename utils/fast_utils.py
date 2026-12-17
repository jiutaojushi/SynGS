import torch
from gaussian_renderer import render_fastgs
from .loss_utils import l1_loss
from fused_ssim import fused_ssim_ as fast_ssim_map
from syngs.rendering import similarity
import random

def sampling_cameras(my_viewpoint_stack):
    ''' Randomly sample a given number of cameras from the viewpoint stack'''

    num_cams = min(10, len(my_viewpoint_stack))
    camlist = []
    for _ in range(num_cams):
        loc = random.randint(0, len(my_viewpoint_stack) - 1)
        camlist.append(my_viewpoint_stack.pop(loc))
    
    return camlist

def get_loss(reconstructed_image, original_image, mode="l1"):
    if mode == "ssim":
        ssim_map = fast_ssim_map(reconstructed_image.unsqueeze(0), original_image.unsqueeze(0), padding="same", train=False)
        if ssim_map.dim() == 4:
            ssim_map = ssim_map[0]
        metric = 1.0 - ssim_map
        metric = metric.detach()
        metric_min = torch.min(metric)
        metric_max = torch.max(metric)
        if metric_max > metric_min:
            metric_norm = (metric - metric_min) / (metric_max - metric_min)
        else:
            metric_norm = torch.zeros_like(metric)
        return metric_norm
    l1_map = torch.mean(torch.abs(reconstructed_image - original_image), 0).detach()
    l1_min = torch.min(l1_map)
    l1_max = torch.max(l1_map)
    if l1_max > l1_min:
        l1_loss_norm = (l1_map - l1_min) / (l1_max - l1_min)
    else:
        l1_loss_norm = torch.zeros_like(l1_map)
    return l1_loss_norm

def compute_photometric_loss(viewpoint_cam, image):
    gt_image = viewpoint_cam.original_image.to(image.device)
    Ll1 = l1_loss(image, gt_image)
    loss = 0.8 * Ll1 + 0.2 * (1.0 - similarity(image, gt_image))
    return loss

def normalize(config_value, value_tensor):
    multiplier = config_value
    value_tensor[value_tensor.isnan()] = 0

    valid_indices = (value_tensor > 0)
    valid_value = value_tensor[valid_indices].to(torch.float32)

    ret_value = torch.zeros_like(value_tensor, dtype=torch.float32)
    ret_value[valid_indices] = multiplier * (valid_value / torch.median(valid_value))

    return ret_value

def compute_otsu_threshold(image):
    # Flatten the image
    pixel_counts = torch.histc(image, bins=256, min=0.0, max=1.0)
    total_pixels = image.numel()
    
    current_weight = 0
    current_mean = 0
    total_mean = torch.sum(torch.arange(256).to(image.device) * pixel_counts) / total_pixels
    
    max_variance = 0
    threshold = 0
    
    for t in range(256):
        prob = pixel_counts[t] / total_pixels
        current_weight += prob
        current_mean += t * prob
        
        if current_weight == 0:
            continue
        if current_weight == 1:
            break
            
        weight_bg = current_weight
        weight_fg = 1 - current_weight
        
        mean_bg = current_mean / weight_bg
        mean_fg = (total_mean - current_mean) / weight_fg
        
        between_class_variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        
        if between_class_variance > max_variance:
            max_variance = between_class_variance
            threshold = t
            
    return threshold / 255.0

def compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, args, DENSIFY = False, metric_mode="l1", active_mask=None):
    """Compute multi-view consistency scores for Gaussians to guide densification.

    For each camera in `camlist` the function renders the scene and computes a
    photometric loss and a binary metric map of high-error pixels. It accumulates
    per-Gaussian counts of views that flagged the Gaussian and a weighted
    photometric score across views.

    Args:
        camlist (list): list of viewpoint camera objects to render from.
        gaussians: current Gaussian representation (model/state) used for rendering.
        pipe: rendering pipeline/context required by `render`.
        bg: background used for rendering.
        args: runtime config containing thresholds (e.g. `loss_thresh`).
        DENSIFY (bool): whether to compute and return the importance score
            used for densification. If False, only the pruning score is computed.

    Returns:
        importance_score (Tensor): per-Gaussian integer counts of how many views
            marked the Gaussian as high-error (floor-averaged across views).
            This output is only returned if `DENSIFY` is True.
        pruning_score (Tensor): normalized (0..1) per-Gaussian score used to
            prioritize densification (higher means worse reconstruction consistency).
    """

    render_gaussians = gaussians
    full_indices = None
    n_full = gaussians.get_xyz.shape[0]
    if active_mask is not None:
        if active_mask.numel() == 0 or int(active_mask.sum().item()) == 0:
            pruning_score = torch.zeros((n_full,), device=gaussians.get_xyz.device, dtype=torch.float32)
            if DENSIFY:
                importance_score = torch.zeros((n_full,), device=gaussians.get_xyz.device, dtype=torch.int32)
            else:
                importance_score = None
            return importance_score, pruning_score
        render_gaussians = gaussians.subset(active_mask)
        full_indices = render_gaussians.full_indices

    full_metric_counts = None
    full_metric_score = None

    if camlist is None or len(camlist) == 0:
        pruning_score = torch.zeros((n_full,), device=gaussians.get_xyz.device, dtype=torch.float32)
        if DENSIFY:
            importance_score = torch.zeros((n_full,), device=gaussians.get_xyz.device, dtype=torch.int32)
        else:
            importance_score = None
        return importance_score, pruning_score

    for view in range(len(camlist)):
        my_viewpoint_cam = camlist[view]
        render_image = render_fastgs(my_viewpoint_cam, render_gaussians, pipe, bg, args.mult)["render"]
        photometric_loss = compute_photometric_loss(my_viewpoint_cam, render_image)

        gt_image = my_viewpoint_cam.original_image.to(render_image.device)
        get_flag = True
        metric_norm = get_loss(render_image, gt_image, mode=metric_mode)
        
        current_l1_thresh = args.loss_thresh

        metric_map = (metric_norm > current_l1_thresh).int()

        render_pkg = render_fastgs(my_viewpoint_cam, render_gaussians, pipe, bg, args.mult, get_flag = get_flag, metric_map = metric_map)

        accum_loss_counts = render_pkg['accum_metric_counts'].reshape(-1)

        if DENSIFY:
            if full_metric_counts is None:
                full_metric_counts = accum_loss_counts.clone()
            else:
                full_metric_counts += accum_loss_counts

        if full_metric_score is None:
            full_metric_score = photometric_loss * accum_loss_counts.clone()
        else:
            full_metric_score += photometric_loss * accum_loss_counts

    if full_metric_score is None or full_metric_score.numel() == 0:
        pruning_score = torch.zeros((render_gaussians.get_xyz.shape[0],), device=gaussians.get_xyz.device, dtype=torch.float32)
    else:
        score_min = torch.min(full_metric_score)
        score_max = torch.max(full_metric_score)
        pruning_score = (full_metric_score - score_min) / (score_max - score_min) if score_max > score_min else torch.zeros_like(full_metric_score)
    
    if DENSIFY:
        if full_metric_counts is None or full_metric_counts.numel() == 0:
            importance_score = torch.zeros((render_gaussians.get_xyz.shape[0],), device=gaussians.get_xyz.device, dtype=torch.int32)
        else:
            importance_score = torch.div(full_metric_counts, len(camlist), rounding_mode='floor')
    else:
        importance_score = None

    if full_indices is None:
        return importance_score, pruning_score

    full_pruning_score = torch.zeros((n_full,), device=pruning_score.device, dtype=pruning_score.dtype)
    full_pruning_score[full_indices] = pruning_score
    if importance_score is None:
        full_importance_score = None
    else:
        full_importance_score = torch.zeros((n_full,), device=importance_score.device, dtype=importance_score.dtype)
        full_importance_score[full_indices] = importance_score
    return full_importance_score, full_pruning_score
