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

import argparse
import json
import math
import os


class ParamGroup:
    def __init__(self, parser, title):
        group = parser.add_argument_group(title)
        self.keys = set()
        self.group = group

    def add(self, name, default, *aliases, **kwargs):
        self.keys.add(name)
        if isinstance(default, bool):
            kwargs['action'] = 'store_true'
        else:
            kwargs['type'] = type(default)
        self.group.add_argument('--' + name, *aliases, default=default, **kwargs)

    def extract(self, args):
        return argparse.Namespace(**{k: v for k, v in vars(args).items() if k in self.keys})


class ModelParams(ParamGroup):
    def __init__(self, parser):
        super().__init__(parser, 'Scene')
        self.add('source_path', '', '-s', required=True)
        self.add('model_path', '', '-m', required=True)
        self.add('images', 'images', '-i')
        self.add('images_t1', '')
        self.add('images_t2', '')
        self.add('resolution', -1, '-r')
        self.add('white_background', False, '-w')
        self.add('data_device', 'cuda')
        self.add('sh_degree', 3, choices=range(4))
        self.add('eval', False)
        self.add('timestep', -1)
        self.add('split_mode', 'auto', choices=['auto', 'all_train', 'llff', 'filename', 'paslcd', 'wat', 'blender_cl'])
        self.add('num_timesteps', -1)

    def extract(self, args):
        scene = super().extract(args)
        scene.source_path = os.path.abspath(scene.source_path)
        scene.model_path = os.path.abspath(scene.model_path)
        return scene


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        super().__init__(parser, 'Rasterization')
        self.add('convert_SHs_python', False)
        self.add('compute_cov3D_python', False)
        self.add('debug', False)


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        super().__init__(parser, 'Optimization')
        self.add('iterations', 30000)
        self.add('position_lr_init', 0.00016)
        self.add('position_lr_final', 0.0000016)
        self.add('position_lr_delay_mult', 0.01)
        self.add('position_lr_max_steps', 30000)
        self.add('opacity_lr', 0.025)
        self.add('scaling_lr', 0.005)
        self.add('rotation_lr', 0.001)
        self.add('percent_dense', 0.001)
        self.add('lambda_dssim', 0.2)
        self.add('densification_interval', 100)
        self.add('opacity_reset_interval', 3000)
        self.add('densify_from_iter', 500)
        self.add('densify_until_iter', 25000)
        self.add('loss_thresh', 0.1)
        self.add('grad_abs_thresh', 0.0012)
        self.add('highfeature_lr', 0.005)
        self.add('lowfeature_lr', 0.0025)
        self.add('grad_thresh', 0.0002)
        self.add('dense', 0.001)
        self.add('mult', 0.5)
        self.add('random_background', False)
        self.add('optimizer_type', 'default', choices=['default', 'sparse_adam'])
        self.add('change_detection_iter', 8000)
        self.add('cl_switch_iter', 10001)
        self.add('change_detection_iter2', -1)
        self.add('cl_switch_iter2', -1)
        self.add('cl_schedule', '', help='JSON list of T2+ steps with detect, switch, timestep and images')
        self.add('lambda_replay', 0.0)
        self.add('replay_ratio', 4)
        self.add('lambda_mask_t1', 0.1)
        self.add('change_loss_weight', 0.0)
        self.add('mask_lambda_warmup_iters', 5000)
        self.add('mask_refine_steps', 500)
        self.add('mask_refine_lr', 0.001)
        self.add('mask_bin_reg', 0.001)
        self.add('vote_ratio', 0.3)
        self.add('mask_bin_thresh', 0.5)
        self.add('mask_bin_thresh_sweep', '', help='Comma-separated additional thresholds for the same mask probabilities')
        self.add('mask_refine_dssim_weight', 1.0)
        self.add('disable_dynamic_static_exchange', False)
        self.add('exchange_promote_k', 2.0, help='Static to dynamic above mean + k * std of static mask logits')
        self.add('exchange_demote_k', 2.0, help='Dynamic to static below mean - k * std of dynamic mask logits')
        self.add('exchange_min_std', 1.0, help='Skip a group when its mask-logit standard deviation is at or below this')
        self.add('exchange_max_ratio', 0.01, help='Maximum fraction per source group per exchange (at least one slot)')
        self.add('exchange_interval', 1000, help='Global iteration interval after mask warmup')
        self.add('cd_dino_thresh', 0.5, help='Minimum normalized DINOv2 difference')
        self.add('cd_ssim_thresh', 0.5, help='Maximum initial SSIM similarity for a changed pixel')
        self.add('cd_l1_thresh', 0.1, help='Minimum blurred L1 difference in re-detection')
        self.add('cd_alpha_thresh', 0.1, help='Minimum visibility for detection and refinement')
        self.add('reverse_detect_l1_only', False)
        self.add('detection_views', 20)
        self.add('use_light_mlp', False)
        self.add('light_mlp_interval', 4, help='Iterations between lighting updates (original effective default: 4)')
        self.add('quiet', False)
        self.add('skip_lpips', False, help='Do not load VGG or compute LPIPS')
        self.add('backup_name', 'dynamic_t0.ply', help='Compatibility name for the T0 dynamic subset')
        self.add('save_initial_masks', False)
        self.add('cd_voting', 'majority', choices=['any', 'majority'])
        self.add('cd_cue', 'intersection', choices=['ssim', 'dino', 'intersection'])
        self.add('lightweight', False, help='Use first-channel SSIM, allow SSIM fallback and omit on-disk end caches')
        self.add('save_intermediate', False, help='Save change-detection diagnostics and cross renders')
        self.add('compact_output', False, help='Omit input copies, disk caches, redundant PLY and previous-view masks')


def extra_mask_thresholds(opt):
    if not opt.mask_bin_thresh_sweep.strip():
        return []
    values = {float(item) for item in opt.mask_bin_thresh_sweep.split(',')}
    if not all(0 <= value <= 1 for value in values):
        raise ValueError('--mask_bin_thresh_sweep must contain numbers between 0 and 1')
    return sorted(values - {opt.mask_bin_thresh})


def build_schedule(dataset, opt):
    """The first transition comes from the two scalar options, the JSON starts at T2."""
    images = dataset.images_t1 or dataset.images
    first_ts = 1 if dataset.timestep == 0 and images == dataset.images else -1
    steps = [dict(detect=opt.change_detection_iter, switch=opt.cl_switch_iter,
                  timestep=first_ts, images=images)]
    if opt.cl_schedule.strip():
        extras = json.loads(opt.cl_schedule)
        if not isinstance(extras, list):
            raise ValueError('--cl_schedule must be a JSON list')
        for step in extras:
            if not isinstance(step, dict) or not {'detect', 'switch'} <= step.keys():
                raise ValueError('Each scheduled step needs detect and switch')
            steps.append(dict(detect=int(step['detect']), switch=int(step['switch']),
                              timestep=int(step.get('timestep', -1)), images=step.get('images', images)))
    elif opt.change_detection_iter2 > 0 or opt.cl_switch_iter2 > 0:
        images = dataset.images_t2 or images
        steps.append(dict(detect=opt.change_detection_iter2, switch=opt.cl_switch_iter2,
                          timestep=2 if dataset.timestep == 0 and images == dataset.images else -1, images=images))
    if (not opt.backup_name or opt.backup_name != os.path.basename(opt.backup_name)
            or not opt.backup_name.endswith('.ply') or opt.backup_name in ('base_static.ply', 'input.ply')):
        raise ValueError('--backup_name must be a non-reserved PLY filename')
    if opt.lambda_replay > 0 and opt.replay_ratio < 1:
        raise ValueError('--replay_ratio must be positive when replay is enabled')
    if opt.mask_refine_steps < 0 or opt.mask_refine_lr < 0:
        raise ValueError('Mask refinement steps and learning rate must be nonnegative')
    if opt.iterations < 1 or min(opt.detection_views, opt.light_mlp_interval, opt.densification_interval,
                                 opt.opacity_reset_interval, opt.position_lr_max_steps) < 1:
        raise ValueError('Iteration counts, detection views and intervals must be positive')
    if not all(0 <= x <= 1 for x in (opt.mask_bin_thresh, opt.vote_ratio, opt.cd_dino_thresh,
                                      opt.cd_ssim_thresh, opt.cd_l1_thresh, opt.cd_alpha_thresh)):
        raise ValueError('Mask, voting and detection thresholds must be between 0 and 1')
    extra_mask_thresholds(opt)
    if not all(math.isfinite(x) and x >= 0 for x in (opt.exchange_promote_k, opt.exchange_demote_k, opt.exchange_min_std)):
        raise ValueError('Exchange k and minimum standard deviation must be finite and nonnegative')
    if not 0 < opt.exchange_max_ratio <= 1 or opt.exchange_interval < 1:
        raise ValueError('Expected 0 < exchange_max_ratio <= 1 and exchange_interval >= 1')
    if opt.change_detection_iter > opt.iterations and len(steps) == 1:
        return []
    previous = 0
    for index, step in enumerate(steps, 1):
        if not isinstance(step['images'], str) or not step['images']:
            raise ValueError(f'T{index} requires an image directory')
        if not previous < step['detect'] <= step['switch']:
            raise ValueError(f'Invalid T{index} timing, expected {previous} < detect <= switch')
        if step['switch'] >= opt.iterations:
            raise ValueError(f'T{index} switch must precede the last training iteration')
        previous = step['switch']
    return steps
