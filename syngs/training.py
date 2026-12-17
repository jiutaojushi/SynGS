"""Continual FastGS training with separate detection and camera switch events."""

import random
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from arguments import build_schedule
from gaussian_renderer import render_fastgs
from scene import GaussianModel, Scene
from scene.light_network import LightMLP
from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
from .features import release_mask_feature_model
from .history import partition, set_schedule, snapshot
from .masks import detect_and_vote, finish_masks, mask_loss, reclassify
from .rendering import evaluate, light_corrections, save_json, similarity
from .views import stage_views


def _parameters(model):
    for optimizer in (model.optimizer, model.shoptimizer):
        if optimizer is not None:
            for group in optimizer.param_groups:
                yield group['name'], group['params'][0]


def _rng_state(device):
    # NumPy arrays cannot be loaded with weights_only=True.
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def _restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)


def _names(views):
    return [[c.image_name for c in split] for split in views]


class Trainer:
    def __init__(self, dataset, opt, pipe, *, checkpoint=None, device='cuda'):
        self.dataset, self.opt, self.pipe = dataset, opt, pipe
        self.schedule = build_schedule(dataset, opt)
        self.root = Path(dataset.model_path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.bg = torch.full((3,), float(dataset.white_background), device=device)
        self.model = GaussianModel(dataset.sh_degree, opt.optimizer_type)
        self.time = self.iteration = self.base_size = 0
        self.elapsed = 0.
        self.exchanges = []
        self.stack = []
        self.previous = ([], [])
        self.cache, self.next_cache = {}, {}
        self.pending = self.upcoming = self.pending_static = None
        self.pre_reset_opacity = self.resume_update = None
        self.light = self.light_optimizer = self.light_cache = None
        if checkpoint:
            self._restore(checkpoint)
        else:
            scene = Scene(dataset, self.model, shuffle=True, export_inputs=not opt.compact_output)
            self.views = scene.getTrainCameras(), scene.getTestCameras()
            self.model.training_setup(opt)
            # FastGS initializes the T1 network before any T0 sampling or pruning.
            self._init_light()
            self.train_bg = self._background()
        self.config = dict(dataset=vars(dataset), optimization=vars(opt), pipeline=vars(pipe), schedule=self.schedule)
        save_json(self.root / 'config.json', self.config)

    def _background(self):
        return torch.rand_like(self.bg) if self.opt.random_background else self.bg

    def _init_light(self):
        if self.opt.use_light_mlp:
            self.light = LightMLP(D=6).to(self.bg.device)
            self.light_optimizer = torch.optim.Adam(self.light.parameters(), lr=1e-3)
            self.light_cache = None

    def _checkpoint(self, update):
        # FastGS exports after backward. Resume needs the unfinished update and
        # accumulated SH gradients, including when this step changes topology.
        grads = {name: p.grad for name, p in _parameters(self.model) if p.grad is not None}
        train, test = _names(self.views)
        state = dict(config=self.config, current_time=self.time, elapsed=self.elapsed,
                     base_id=self.model.base_id, base_size=self.base_size, gradients=grads, stack=self.stack,
                     views=train, test_views=test, previous_views=_names(self.previous), pending=self.pending,
                     pending_static=self.pending_static, cache=self.cache, next_cache=self.next_cache,
                     pre_reset_opacity=self.pre_reset_opacity, train_bg=self.train_bg,
                     update=update, rng=_rng_state(self.bg.device), exchanges=self.exchanges)
        if self.light is not None:
            state.update(light=self.light.state_dict(), light_optimizer=self.light_optimizer.state_dict(),
                         light_cache=self.light_cache, light_grads=[p.grad for p in self.light.parameters()])
        path = self.root / f'chkpnt{self.iteration}.pth'
        tmp = path.with_suffix('.pth.tmp')
        torch.save((self.model.capture(self.opt.optimizer_type), self.iteration, state), tmp)
        tmp.replace(path)

    def _restore(self, checkpoint):
        # Keep image caches, RNG tensors and Adam step counters on the host.
        params, self.iteration, state = torch.load(checkpoint, weights_only=True,
                                                  map_location={'cuda:0': str(self.bg.device)})
        config = state['config']
        if config['schedule'] != self.schedule:
            raise ValueError('Checkpoint schedule differs from this run')
        for key in ('sh_degree', 'images', 'timestep', 'split_mode', 'num_timesteps', 'resolution', 'eval', 'white_background'):
            if config['dataset'][key] != getattr(self.dataset, key):
                raise ValueError(f'Checkpoint requires the original --{key}')
        for key in ('optimizer_type', 'use_light_mlp', 'iterations'):
            if config['optimization'][key] != getattr(self.opt, key):
                raise ValueError(f'Checkpoint requires the original --{key}')
        self.time, self.elapsed = state['current_time'], state['elapsed']
        self.exchanges = state.get('exchanges', [])
        self.stack, self.cache, self.pending = state['stack'], state['cache'], state['pending']
        self.next_cache = state.get('next_cache', {})
        self.pending_static = state.get('pending_static')
        self.pre_reset_opacity = state.get('pre_reset_opacity')
        self.resume_update = state.get('update')
        self.train_bg = state.get('train_bg', self.bg)
        order = (state['views'], state['test_views']) if 'test_views' in state else None
        self.views = stage_views(self.dataset, self.schedule, self.time, order=order)
        if state['views'] != _names(self.views)[0]:
            raise ValueError('Training views changed since the checkpoint')
        self.model.restore(params, self.opt)
        self.model.base_id = state['base_id']
        if self.model.base_id is not None:
            if not (self.root / 'base_static.ply').is_file():
                raise FileNotFoundError('Resume in the original model directory with its T0 base and history')
            self.base_size = state['base_size'] if 'base_size' in state else int(self.model.freeze_mask.sum())
            if self.time:
                self.previous = stage_views(self.dataset, self.schedule, self.time - 1, order=state.get('previous_views'))
                self.model._cl_iter_offset = self.schedule[self.time - 1]['switch'] + 1
            set_schedule(self.model, self.opt, max(1, self.time))
        self._init_light()
        if self.light is not None and 'light' in state:
            self.light.load_state_dict(state['light'])
            self.light_optimizer.load_state_dict(state['light_optimizer'])
            self.light_cache = state.get('light_cache')
            for param, grad in zip(self.light.parameters(), state.get('light_grads', [])):
                param.grad = grad
        for name, param in _parameters(self.model):
            param.grad = state['gradients'].get(name)
        _restore_rng(state['rng'], self.bg.device)
        if 'update' not in state and self.pending is not None:
            warnings.warn('Legacy checkpoint lacks the original vote and pre-update state. '
                          'Reconstructing the partition from saved masks.', RuntimeWarning)
            self._detect(legacy_masks=self.pending)
            if self.time == 0 and self.iteration == self.schedule[0]['switch']:
                self.next_cache = self._render_cache()

    def _next_views(self):
        if self.upcoming is None:
            self.upcoming = stage_views(self.dataset, self.schedule, self.time + 1)
        return self.upcoming

    def _render_cache(self):
        opt = self.opt
        directory = self.root / f't{self.time}_end_cache'
        export = not (opt.lightweight or opt.compact_output)
        cache = dict(end={}, cross={})
        for split, cameras in zip(('train', 'test'), self.views):
            evaluate(cameras, self.model, self.pipe, self.bg, opt.mult, label=f'T{self.time} {split}',
                     output=directory / split if export else None, cache=cache['end'],
                     light=self.light if self.time else None, metrics=not opt.lightweight,
                     training_metrics=True, skip_lpips=opt.skip_lpips, quiet=opt.quiet)
        train, test = self._next_views()
        evaluate(train + test, self.model, self.pipe, self.bg, opt.mult, label='Cross render',
                 output=directory / 'cross' if opt.save_intermediate else None,
                 cache=cache['cross'], metrics=False, quiet=opt.quiet)
        return cache

    def _finish_masks(self, *, final):
        finish_masks(self.model, self.pipe, self._background(), self.opt, self.root, self.time,
                     self.previous[0] + self.previous[1], self.views[0] + self.views[1], self.cache,
                     opacity_override=self.pre_reset_opacity if final else None)
        if final:
            release_mask_feature_model()
            self.cache.clear()
            self.previous = ([], [])

    def _detect(self, *, legacy_masks=None):
        opt, model = self.opt, self.model
        bg = self._background()
        if self.time:
            # Both the end cache and the prior transition need the old partition.
            snapshot(self.root, self.time, model, self.light)
            self.next_cache = self._render_cache()
            self._finish_masks(final=False)
        train, _ = self._next_views()
        directory = self.root / 'change_detection_vis' / f't{self.time}_to_t{self.time + 1}'
        self.pending, static = detect_and_vote(train, model, self.pipe, bg, opt, directory, masks=legacy_masks)
        release_mask_feature_model()
        self.stack.clear()
        if not self.time:
            self.base_size = partition(model, static, 1, opt)
            snapshot(self.root, 0, model, backup_name=opt.backup_name)
        else:
            self.pending_static = static
            model.freeze_mask = torch.arange(len(model.get_xyz), device=bg.device) < self.base_size

    def _switch(self):
        if self.pending is None:
            raise ValueError(f'Missing pending detection for T{self.time + 1}')
        upcoming = self._next_views()
        self.time += 1
        self.model._cl_iter_offset = self.iteration
        if self.time > 1:
            self._init_light()
            self.base_size = partition(self.model, self.pending_static, self.time, self.opt)
        self.previous, self.views = self.views, upcoming
        random.shuffle(self.views[0])
        self.cache = dict(self.next_cache, masks=self.pending)
        self.next_cache = {}
        self.upcoming = self.pending = self.pending_static = None
        self.stack.clear()

    def _replay_loss(self):
        camera = random.choice(self.previous[0])
        teacher = self.cache['end'].get(camera.image_name)
        mask = self.cache['masks'].get(camera.image_name)
        if teacher is None or mask is None or mask.shape[-2:] != teacher.shape[-2:]:
            return 0.
        teacher = teacher.to(self.bg.device)
        keep = (1 - mask.to(teacher)).expand_as(teacher)
        image = render_fastgs(camera, self.model, self.pipe, self.train_bg, self.opt.mult)['render'].clamp(0, 1)
        l1 = ((image - teacher) * keep).abs().sum() / (keep.sum() + 1e-6)
        composite = image * keep + teacher * (1 - keep)
        weight = self.opt.lambda_dssim
        return (1 - weight) * l1 + weight * (1 - similarity(composite, teacher))

    def _lighting(self, camera):
        if self.light is None or not self.time:
            return {}, False
        self.light_optimizer.zero_grad(set_to_none=True)
        if self.light_cache is not None:
            last, correction = self.light_cache
            if self.iteration - last < self.opt.light_mlp_interval:
                return correction, False
        model = self.model
        static = model.comp_id == 0 if self.base_size else model.freeze_mask
        if self.time > 1 and self.base_size:
            static[self.base_size:] = False
        correction = light_corrections(model, camera, self.light, static)
        self.light_cache = self.iteration, {key: value.detach() for key, value in correction.items()}
        return correction, True

    def _backward(self):
        opt, model, i = self.opt, self.model, self.iteration
        model.update_learning_rate(i)
        if i % 1000 == 0:
            model.oneupSHdegree()
        if not self.stack:
            self.stack = list(range(len(self.views[0])))
        index = self.stack.pop(random.randint(0, len(self.stack) - 1))
        camera = self.views[0][index]
        correction, light_step = self._lighting(camera)
        dynamic = None
        if model.freeze_mask is not None:
            dynamic = model.comp_id == self.time * 10 + 1 if self.time else ~model.freeze_mask
        result = render_fastgs(camera, model, self.pipe, self.train_bg, opt.mult,
                               grad_mask_geom=None if dynamic is None else dynamic.byte(), **correction)
        rgb = result['render']
        gt = camera.original_image.to(rgb.device)
        mask = self.cache.get('masks', {}).get(camera.image_name)
        error = (rgb - gt).abs()
        if mask is not None:
            mask = mask.to(rgb)
            if opt.change_loss_weight > 0:
                error = error * (1 + opt.change_loss_weight * mask)
        loss = (1 - opt.lambda_dssim) * error.mean() + opt.lambda_dssim * (1 - similarity(rgb, gt))
        if light_step and correction:
            loss = loss + 0.001 * sum(t.abs().mean() for t in correction.values())
        if mask is not None and dynamic is not None and dynamic.any():
            # FastGS uses the first switch as the common warmup origin, even at T2+.
            warmup = min(1., (i - opt.cl_switch_iter) / max(1, opt.mask_lambda_warmup_iters))
            loss = loss + warmup * opt.lambda_mask_t1 * mask_loss(camera, mask, model, self.pipe, opt, dynamic=dynamic)
        if self.time == 1 and opt.lambda_replay > 0 and (i - model._cl_iter_offset) % opt.replay_ratio == 0:
            loss = loss + opt.lambda_replay * self._replay_loss()
        loss.backward()
        model.zero_grad_for_frozen()
        update = dict(radii=result['radii'].reshape(-1), grad=result['viewspace_points'].grad, light_step=light_step)
        return loss.detach(), update

    def _densify(self, radii, grad):
        opt, model, i = self.opt, self.model, self.iteration
        visible = radii > 0
        model.max_radii2D[visible] = torch.maximum(model.max_radii2D[visible], radii[visible])
        model.accumulate_gradients(grad, visible)
        if i > opt.densify_from_iter and i % opt.densification_interval == 0:
            cameras = sampling_cameras(self.views[0].copy())
            active = ~model.freeze_mask if self.time else None
            if active is None or active.any():
                scores = compute_gaussian_score_fastgs(cameras, model, self.pipe, self.train_bg, opt,
                                                        DENSIFY=True, active_mask=active)
                model.densify_and_prune_fastgs(20 if i > opt.opacity_reset_interval else None, 0.005,
                                               model.spatial_lr_scale, radii, opt, *scores, active_mask=active)
                self.light_cache = None
        reset = i % opt.opacity_reset_interval == 0 or (self.dataset.white_background and i == opt.densify_from_iter)
        local = i - getattr(model, '_cl_iter_offset', 0)
        if reset and local > opt.opacity_reset_interval:
            self.pre_reset_opacity = model._opacity.detach().clone()
            model.reset_opacity()

    @torch.no_grad()
    def _update(self, radii, grad, light_step):
        opt, model, i = self.opt, self.model, self.iteration
        if i < opt.densify_until_iter:
            self._densify(radii, grad)
        if (self.time and not opt.disable_dynamic_static_exchange and i > opt.cl_switch_iter + opt.mask_lambda_warmup_iters
                and i % opt.exchange_interval == 0):
            promoted, demoted = reclassify(model, self.time, opt.exchange_promote_k, opt.exchange_max_ratio,
                                          demote_k=opt.exchange_demote_k, min_std=opt.exchange_min_std)
            # The final update influences refined masks, but occurs after the RGB snapshot.
            self.exchanges.append(dict(iteration=i, stage=self.time, promoted=promoted, demoted=demoted))
        if i == opt.iterations:
            return
        if opt.optimizer_type == 'sparse_adam':
            model.optimizer.step(radii > 0, len(radii))
            model.optimizer.zero_grad(set_to_none=True)
        else:
            model.optimizer_step(i)
        if light_step:
            self.light_optimizer.step()

    def _evaluate(self, *, report):
        train, test = self.views
        light = self.light if self.time else None
        if report and not self.opt.skip_lpips:
            subset = [train[i % len(train)] for i in range(5, 30, 5)]
            for split, cameras in (('test', test), ('train', subset)):
                evaluate(cameras, self.model, self.pipe, self.bg, self.opt.mult, label=f'Training report ({split})',
                         light=light, quiet=self.opt.quiet, training_metrics=True)
        split = 'test' if test else 'train'
        metrics = evaluate(test or train, self.model, self.pipe, self.bg, self.opt.mult,
                           label=f'Iteration {self.iteration} ({split})', light=light, skip_lpips=self.opt.skip_lpips,
                           quiet=self.opt.quiet, per_view=self.opt.compact_output)
        save_json(self.root / 'evaluation' / f'iteration_{self.iteration}.json', metrics)

    def run(self, *, test_iterations=(), save_iterations=(), checkpoint_iterations=(), stop_at_iteration=None):
        end = self.opt.iterations
        stop = end if stop_at_iteration is None else stop_at_iteration
        if stop_at_iteration is not None and not self.iteration < stop <= end:
            raise ValueError(f'Expected {self.iteration} < stop_at_iteration <= {end}')
        if self.resume_update is not None:
            if self.resume_update.pop('report', False):
                self._evaluate(report=True)
            self._update(**self.resume_update)
            self.resume_update = None
        progress = tqdm(range(self.iteration + 1, stop + 1), initial=self.iteration, total=stop,
                        desc='SynGS', disable=self.opt.quiet)
        for i in progress:
            self.iteration = i
            if self.time < len(self.schedule) and i == self.schedule[self.time]['switch'] + 1:
                self._switch()
            if self.time < len(self.schedule) and i == self.schedule[self.time]['detect']:
                self._detect()
            if self.schedule and i == self.schedule[0]['switch']:
                self.next_cache = self._render_cache()
            start = perf_counter()
            loss, update = self._backward()
            if i % 10 == 0 and not self.opt.quiet:
                progress.set_postfix(stage=self.time, loss=float(loss), points=len(self.model.get_xyz))
            self.elapsed += perf_counter() - start
            if i in save_iterations or (i == end and not self.opt.compact_output):
                self.model.save_ply(self.root / 'point_cloud' / f'iteration_{i}' / 'point_cloud.ply')
            if i == end:
                snapshot(self.root, self.time, self.model, self.light, self.opt.backup_name)
            # The extra PASLCD pause evaluation is not a FastGS training report.
            pause = i == stop and stop < end
            report = i in test_iterations and not pause
            if i in checkpoint_iterations or i == stop_at_iteration:
                self._checkpoint(dict(update, report=report))
            if i in test_iterations:
                self._evaluate(report=report)
            if pause:
                break
            start = perf_counter()
            self._update(**update)
            if self.bg.is_cuda:
                torch.cuda.synchronize(self.bg.device)
            self.elapsed += perf_counter() - start
        save_json(self.root / 'training_time.json', dict(training_time_seconds=self.elapsed))
        if stop == end and self.time and self.cache:
            save_json(self.root / 'exchanges.json', self.exchanges)
            self._finish_masks(final=True)
        return self.model
