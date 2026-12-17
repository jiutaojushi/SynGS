"""Time-step snapshots relative to an immutable T0 point cloud."""

import torch

from scene import GaussianModel
from scene.light_network import LightMLP
from utils.general_utils import get_expon_lr_func


def set_schedule(model, opt, time):
    offset = opt.change_detection_iter if time == 1 else model._cl_iter_offset
    duration = opt.iterations - (offset if time == 1 else opt.cl_switch_iter)
    schedule = get_expon_lr_func(opt.position_lr_init * model.spatial_lr_scale,
                                 opt.position_lr_final * model.spatial_lr_scale,
                                 lr_delay_mult=opt.position_lr_delay_mult, max_steps=duration)
    model.xyz_scheduler_args = lambda step: schedule(step - offset)


@torch.no_grad()
def partition(model, static, time, opt):
    """Partition all T0 rows at detection, or drop the previous dynamics at a later switch."""
    device = model.get_xyz.device
    survivors = torch.arange(len(model.get_xyz), device=device)
    if time > 1:
        # FastGS keeps detection labels by position and treats additions as static.
        static = torch.nn.functional.pad(static, (0, len(survivors) - len(static)), value=True)
        keep = model.comp_id != (time - 1) * 10 + 1
        if keep.any():
            survivors = survivors[keep]
            static = static[keep]
    if static.shape != survivors.shape or static.dtype != torch.bool:
        raise ValueError(f'T{time} expected {len(survivors)} boolean partition labels, received {len(static)}')
    order = torch.cat((survivors[static], survivors[~static]))
    model.reorder_points(order)
    size = int(static.sum())
    model.freeze_mask = torch.arange(len(order), device=device) < size
    model.comp_id = (~model.freeze_mask).int() * (10 * time + 1)
    if time == 1:
        model.base_id = torch.arange(len(order), device=device)
    model.base_id[size:] = -1
    model._mask_logit[:size] = -3. if time == 1 else -5.
    model._mask_logit[size:] = 0.
    model.training_setup(opt)
    set_schedule(model, opt, time)
    print(f'[SynGS] T{time} static={size}, dynamic={len(order) - size}')
    return size


def light_path(root, time):
    return root / 'light_mlp' / f'light_mlp_t{time}.pth'


@torch.no_grad()
def snapshot(root, time, model, light=None, backup_name='dynamic_t0.ply', *, initial_static=None):
    """Share T0 geometry, store each stage's gates and only its additional geometry."""
    static = model.freeze_mask if initial_static is None else initial_static
    if static is None and time == 0:
        static = torch.ones(len(model.get_xyz), dtype=torch.bool, device=model.get_xyz.device)
    directory = root / 'dynamic'
    directory.mkdir(parents=True, exist_ok=True)
    dynamic = directory / f'dynamic_t{time}.ply'
    model.save_ply_subset(dynamic, ~static)
    if time == 0:
        model.save_ply_subset(root / 'base_static.ply', static)
        if backup_name != dynamic.name:
            model.save_ply_subset(root / backup_name, ~static)
    else:
        shared = static & (model.base_id >= 0)
        extra = static & ~shared
        # A dynamic point demoted to static has no immutable T0 row.
        if extra.any():
            model.save_ply_subset(root / 'base_extra' / f'base_extra_t{time}.ply', extra)
        if light is not None:
            path = light_path(root, time)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(light.state_dict(), path)
    state = dict(degree=model.active_sh_degree, total=len(static), static=int(static.sum()))
    if time:
        # The densification cap also changes frozen opacities. Preserve those values
        # and the raster order without duplicating the entire T0 point cloud.
        rows = torch.cat([torch.where(group)[0] for group in (shared, extra, ~static)])
        state.update(ids=model.base_id[shared].cpu(), logits=model._mask_logit[shared].cpu(),
                     opacity=model._opacity[shared].cpu(), order=rows.argsort().cpu(),
                     extra=int(extra.sum()), extra_logits=model._mask_logit[extra].cpu())
    torch.save(state, directory / f'state_t{time}.pt')
    return state['static']


@torch.no_grad()
def compose(root, time, degree, device):
    state = torch.load(root / 'dynamic' / f'state_t{time}.pt', map_location='cpu', weights_only=True)
    model = GaussianModel(degree)
    model.load_ply(root / 'base_static.ply', device=device)
    if time:
        model.reorder_points(state['ids'].to(device))
        model._mask_logit.copy_(state['logits'])
        if 'opacity' in state:
            model._opacity.copy_(state['opacity'])
        if state['extra']:
            model.concat_ply(root / 'base_extra' / f'base_extra_t{time}.ply')
            if 'extra_logits' in state:
                model._mask_logit[-state['extra']:].copy_(state['extra_logits'])
    if len(model.get_xyz) != state['static']:
        raise ValueError(f'T{time} snapshot has inconsistent static geometry')
    model.concat_ply(root / 'dynamic' / f'dynamic_t{time}.ply')
    if len(model.get_xyz) != state['total']:
        raise ValueError(f'T{time} snapshot has inconsistent dynamic geometry')
    model.active_sh_degree = state['degree']
    model.freeze_mask = torch.arange(state['total'], device=device) < state['static']
    model.comp_id = (~model.freeze_mask).int() * (10 * time + 1)
    if 'order' in state:
        # Only the point attributes and partition are needed for inference.
        order = state['order'].to(device)
        for name in ('_xyz', '_features_dc', '_features_rest', '_opacity', '_scaling', '_rotation',
                     '_mask_logit', 'freeze_mask', 'comp_id'):
            setattr(model, name, getattr(model, name)[order])
    return model


def load_light(root, time, device, state=None):
    if time == 0:
        return None
    if state is None:
        state = torch.load(light_path(root, time), weights_only=True, map_location=device)
    light = LightMLP(D=6).to(device)
    light.load_state_dict(state)
    return light.eval()
