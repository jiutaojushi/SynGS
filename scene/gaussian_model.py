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

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation, identity_gate
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

class GaussianModelSubset:
    def __init__(self, parent, indices):
        self.parent = parent
        self.indices = indices
        self.active_sh_degree = parent.active_sh_degree
        self.max_sh_degree = parent.max_sh_degree

    @property
    def full_indices(self):
        return self.indices

    @property
    def get_xyz(self):
        return self.parent._xyz[self.indices]

    @property
    def get_features_dc(self):
        return self.parent._features_dc[self.indices]

    @property
    def get_features_rest(self):
        return self.parent._features_rest[self.indices]

    @property
    def get_features(self):
        return torch.cat((self.get_features_dc, self.get_features_rest), dim=1)

    @property
    def get_scaling(self):
        return self.parent.scaling_activation(self.parent._scaling[self.indices])

    @property
    def get_rotation(self):
        return self.parent.rotation_activation(self.parent._rotation[self.indices])

    @property
    def get_opacity(self):
        return self.parent.opacity_activation(self.parent._opacity[self.indices])

    def get_covariance(self, scaling_modifier=1):
        return self.parent.covariance_activation(self.get_scaling, scaling_modifier, self.parent._rotation[self.indices])

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def modify_functions(self):
        old_opacities = self.get_opacity.clone()
        self.opacity_activation = torch.abs
        self.inverse_opacity_activation = identity_gate
        self._opacity = self.opacity_activation(old_opacities)

    def __init__(self, sh_degree, optimizer_type="default"):
        self.active_sh_degree = 0
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.xyz_gradient_accum_abs = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.shoptimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.freeze_mask = None
        self.tmp_radii = None
        self.comp_id = None
        # Row in the immutable T0 base. A negative value denotes a later addition.
        self.base_id = None
        self.setup_functions()

    def zero_grad_for_frozen(self):
        if self.freeze_mask is None:
            return
        
        # Ensure mask is on correct device
        if self.freeze_mask.device != self._xyz.device:
            self.freeze_mask = self.freeze_mask.to(self._xyz.device)

        # Zero out gradients for frozen gaussians
        # We need to handle all optimized parameters
        params_to_freeze = [
            self._xyz, self._features_dc, self._features_rest,
            self._scaling, self._rotation, self._opacity,
            # Mask supervision still updates the gate of a frozen point.
        ]
        
        for param in params_to_freeze:
            if param.grad is not None:
                param.grad[self.freeze_mask] = 0.0

    def capture(self, optimizer_type):
        if optimizer_type == "default":
            return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self._mask_logit,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.xyz_gradient_accum_abs,
            self.denom,
            self.optimizer.state_dict(),
            self.shoptimizer.state_dict(),
            self.spatial_lr_scale,
            self.freeze_mask,
            getattr(self, 'comp_id', None)
        )
        else:
            return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self._mask_logit,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.xyz_gradient_accum_abs,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.freeze_mask,
            getattr(self, 'comp_id', None)
        )
    
    def restore(self, model_args, training_args):
        # Handle optional freeze_mask
        self.freeze_mask = None
        self.comp_id = None
        
        # Check for extended capture (with freeze_mask)
        # Expected lengths with mask_logit:
        # Default: 15 (base) -> 16 (with freeze_mask)
        if len(model_args) == 17:
             self.freeze_mask = model_args[-2]
             self.comp_id = model_args[-1]
             model_args = model_args[:-2]
        elif len(model_args) == 16:
             # Could be: Default (with freeze_mask) OR Sparse (with freeze_mask and comp_id)
             if self.optimizer_type != "default":
                 # Sparse: 14 base + freeze_mask + comp_id = 16
                 self.freeze_mask = model_args[-2]
                 self.comp_id = model_args[-1]
                 model_args = model_args[:-2]
             else:
                 # Default: 15 base + freeze_mask = 16
                 self.freeze_mask = model_args[-1]
                 model_args = model_args[:-1]
        elif len(model_args) == 15:
             # Ambiguity: Default (base) OR Sparse (freeze)
             # If sparse optimizer, it's likely Sparse + FreezeMask
             if self.optimizer_type != "default":
                 self.freeze_mask = model_args[-1]
                 model_args = model_args[:-1]
             else:
                 # Default optimizer. Could be Default Base (15) OR Default + Freeze (Old 15)
                 # Check last arg type. New base ends with spatial_lr_scale (float)
                 # Old freeze ends with freeze_mask (Tensor/None)
                 if not isinstance(model_args[-1], (float, int)):
                     self.freeze_mask = model_args[-1]
                     model_args = model_args[:-1]

        if self.optimizer_type == "default":
            if len(model_args) == 15:
                (self.active_sh_degree, 
                self._xyz, 
                self._features_dc, 
                self._features_rest,
                self._scaling, 
                self._rotation, 
                self._opacity,
                self._mask_logit,
                self.max_radii2D, 
                xyz_gradient_accum,
                xyz_gradient_accum_abs, 
                denom,
                opt_dict, 
                shopt_dict,
                self.spatial_lr_scale) = model_args
            else:
                (self.active_sh_degree, 
                self._xyz, 
                self._features_dc, 
                self._features_rest,
                self._scaling, 
                self._rotation, 
                self._opacity,
                self.max_radii2D, 
                xyz_gradient_accum,
                xyz_gradient_accum_abs, 
                denom,
                opt_dict, 
                shopt_dict,
                self.spatial_lr_scale) = model_args
                self._mask_logit = nn.Parameter(torch.zeros((self._xyz.shape[0], 1), device="cuda").requires_grad_(True))
            
            self.training_setup(training_args)
            self.xyz_gradient_accum = xyz_gradient_accum
            self.xyz_gradient_accum_abs = xyz_gradient_accum_abs
            self.denom = denom
            self.optimizer.load_state_dict(opt_dict)
            self.shoptimizer.load_state_dict(shopt_dict)
        else:
             if len(model_args) == 14:
                (self.active_sh_degree, 
                self._xyz, 
                self._features_dc, 
                self._features_rest,
                self._scaling, 
                self._rotation, 
                self._opacity,
                self._mask_logit,
                self.max_radii2D, 
                xyz_gradient_accum,
                xyz_gradient_accum_abs, 
                denom,
                opt_dict, 
                self.spatial_lr_scale) = model_args
             else:
                (self.active_sh_degree, 
                self._xyz, 
                self._features_dc, 
                self._features_rest,
                self._scaling, 
                self._rotation, 
                self._opacity,
                self.max_radii2D, 
                xyz_gradient_accum,
                xyz_gradient_accum_abs, 
                denom,
                opt_dict, 
                self.spatial_lr_scale) = model_args
                self._mask_logit = nn.Parameter(torch.zeros((self._xyz.shape[0], 1), device="cuda").requires_grad_(True))
            
             self.training_setup(training_args)
             self.xyz_gradient_accum = xyz_gradient_accum
             self.xyz_gradient_accum_abs = xyz_gradient_accum_abs
             self.denom = denom
             self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        return self._features_dc
    
    @property
    def get_features_rest(self):
        return self._features_rest
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def subset(self, mask_or_indices):
        if isinstance(mask_or_indices, torch.Tensor) and mask_or_indices.dtype == torch.bool:
            indices = torch.nonzero(mask_or_indices, as_tuple=False).squeeze(1)
        else:
            indices = mask_or_indices
        return GaussianModelSubset(self, indices)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        from simple_knn._C import distCUDA2

        self.spatial_lr_scale = float(spatial_lr_scale)
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        
        # Initialize Mask Logit (default to 0.0 -> sigmoid(0) = 0.5, or better, low probability)
        # Let's init to -2.0 (sigmoid(-2) ~= 0.12) to start with low mask confidence?
        # Or 0.0? Let's use 0.0 for now.
        mask_logits = torch.zeros((fused_point_cloud.shape[0], 1), device="cuda")
        self._mask_logit = nn.Parameter(mask_logits.requires_grad_(True))
        
        self.max_radii2D = self.get_xyz.new_zeros(len(self.get_xyz))
        self.comp_id = torch.zeros((self.get_xyz.shape[0],), device="cuda", dtype=torch.int32)

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = self.get_xyz.new_zeros((len(self.get_xyz), 1))
        self.xyz_gradient_accum_abs = self.get_xyz.new_zeros((len(self.get_xyz), 1))
        self.denom = self.get_xyz.new_zeros((len(self.get_xyz), 1))

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.lowfeature_lr, "name": "f_dc"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            {'params': [self._mask_logit], 'lr': training_args.opacity_lr, "name": "mask"} # Use opacity LR for mask?
        ]
        sh_l = [{'params': [self._features_rest], 'lr': training_args.highfeature_lr / 20.0, "name": "f_rest"}]

        if self.optimizer_type == "default":
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
            self.shoptimizer = torch.optim.Adam(sh_l, lr=0.0, eps=1e-15)
        elif self.optimizer_type == "sparse_adam":
            from diff_gaussian_rasterization_fastgs import SparseGaussianAdam
            self.optimizer = SparseGaussianAdam(l + sh_l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def optimizer_step(self, iteration):
        ''' An optimization schdeuler. The goal is similar to the sparse Adam of taming 3dgs.'''
        # Use CL-phase-relative iteration so each timestep gets the full
        # optimizer schedule (frequent steps early, sparser later).
        # Without this, T2 at global iter 20001-30000 always hits the else
        # branch and only steps every 64 iters (~156 total vs T1's ~5156).
        local_iter = iteration - getattr(self, '_cl_iter_offset', 0)
        if local_iter <= 15000:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none = True)
            if local_iter % 16 == 0:
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none = True)
        elif local_iter <= 20000:
            if local_iter % 32 ==0:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none = True)
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none = True)
        else:
            if local_iter % 64 ==0:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none = True)
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none = True)

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        l.append('mask')
        return l

    def construct_list_of_attributes_compact(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        l.append('mask')
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        mask = torch.sigmoid(self._mask_logit).detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, mask), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def save_ply_subset(self, path, mask):
        mkdir_p(os.path.dirname(path))

        # Filter by mask first
        xyz = self._xyz[mask]
        features_dc = self._features_dc[mask]
        features_rest = self._features_rest[mask]
        opacities = self._opacity[mask]
        scale = self._scaling[mask]
        rotation = self._rotation[mask]
        mask_attr = torch.sigmoid(self._mask_logit[mask])

        xyz = xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = opacities.detach().cpu().numpy()
        scale = scale.detach().cpu().numpy()
        rotation = rotation.detach().cpu().numpy()
        mask_attr = mask_attr.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, mask_attr), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def save_ply_compact(self, path, mask=None):
        mkdir_p(os.path.dirname(path))
        if mask is None:
            xyz = self._xyz
            opacities = self._opacity
            scale = self._scaling
            rotation = self._rotation
            mask_attr = torch.sigmoid(self._mask_logit)
        else:
            xyz = self._xyz[mask]
            opacities = self._opacity[mask]
            scale = self._scaling[mask]
            rotation = self._rotation[mask]
            mask_attr = torch.sigmoid(self._mask_logit[mask])

        xyz = xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        opacities = opacities.detach().cpu().numpy()
        scale = scale.detach().cpu().numpy()
        rotation = rotation.detach().cpu().numpy()
        mask_attr = mask_attr.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes_compact()]
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, opacities, scale, rotation, mask_attr), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def save_ply_split(self, path):
        # This function saves the model into two parts: static and dynamic.
        # It relies on self.freeze_mask.
        # If freeze_mask is None, it saves everything as dynamic (or static, depending on interpretation).
        # Here we assume: Frozen = Static (Background), Not Frozen = Dynamic (New/Changed)
        
        dir_path = os.path.dirname(path)
        mkdir_p(dir_path)
        basename = os.path.basename(path)
        name, ext = os.path.splitext(basename)
        
        static_path = os.path.join(dir_path, f"{name}_static{ext}")
        dynamic_path = os.path.join(dir_path, f"{name}_dynamic{ext}")
        
        if self.freeze_mask is None:
            # If no mask, save everything as static (base)
            print(f"No freeze_mask found. Saving everything to {static_path}")
            self.save_ply(static_path)
        else:
            # Ensure mask is on CPU for boolean indexing if needed, or keep on GPU
            # save_ply_subset handles the mask on whatever device it is (it indexes tensors)
            
            # Save Static (Frozen)
            self.save_ply_subset(static_path, self.freeze_mask)
            
            # Save Dynamic (Not Frozen)
            self.save_ply_subset(dynamic_path, ~self.freeze_mask)
            
            print(f"Saved split model: {static_path} (Static) and {dynamic_path} (Dynamic)")

    def concat_ply(self, path):
        plydata = PlyData.read(path)

        props = plydata.elements[0].properties
        prop_names = {p.name for p in props}

        xyz = np.stack(
            (
                np.asarray(plydata.elements[0]["x"]),
                np.asarray(plydata.elements[0]["y"]),
                np.asarray(plydata.elements[0]["z"]),
            ),
            axis=1,
        )

        if "opacity" in prop_names:
            opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]
        else:
            opacities = (0.01 * np.ones((xyz.shape[0], 1), dtype=np.float32))

        if all(k in prop_names for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
            features_dc = np.zeros((xyz.shape[0], 3, 1), dtype=np.float32)
            features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
            features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
            features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])
        else:
            features_dc = np.zeros((xyz.shape[0], 3, 1), dtype=np.float32)

        extra_f_names = [p.name for p in props if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
        expected_extra = 3 * ((self.max_sh_degree + 1) ** 2 - 1)
        if len(extra_f_names) == 0:
            features_extra = np.zeros((xyz.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1), dtype=np.float32)
        else:
            features_extra_flat = np.zeros((xyz.shape[0], len(extra_f_names)), dtype=np.float32)
            for idx, attr_name in enumerate(extra_f_names):
                features_extra_flat[:, idx] = np.asarray(plydata.elements[0][attr_name])
            if features_extra_flat.shape[1] < expected_extra:
                pad = expected_extra - features_extra_flat.shape[1]
                features_extra_flat = np.concatenate(
                    [features_extra_flat, np.zeros((xyz.shape[0], pad), dtype=np.float32)], axis=1
                )
            elif features_extra_flat.shape[1] > expected_extra:
                features_extra_flat = features_extra_flat[:, :expected_extra]
            features_extra = features_extra_flat.reshape((features_extra_flat.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in props if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
        expected_scale_dim = int(self._scaling.shape[1]) if hasattr(self, "_scaling") and self._scaling.numel() > 0 else 3
        if len(scale_names) == 0:
            scales = np.zeros((xyz.shape[0], expected_scale_dim), dtype=np.float32)
        else:
            scales = np.zeros((xyz.shape[0], len(scale_names)), dtype=np.float32)
            for idx, attr_name in enumerate(scale_names):
                scales[:, idx] = np.asarray(plydata.elements[0][attr_name])
            if scales.shape[1] < expected_scale_dim:
                pad = expected_scale_dim - scales.shape[1]
                scales = np.concatenate([scales, np.zeros((xyz.shape[0], pad), dtype=np.float32)], axis=1)
            elif scales.shape[1] > expected_scale_dim:
                scales = scales[:, :expected_scale_dim]

        rot_names = [p.name for p in props if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
        expected_rot_dim = int(self._rotation.shape[1]) if hasattr(self, "_rotation") and self._rotation.numel() > 0 else 4
        if len(rot_names) == 0:
            rots = np.zeros((xyz.shape[0], expected_rot_dim), dtype=np.float32)
            if expected_rot_dim > 0:
                rots[:, 0] = 1.0
        else:
            rots = np.zeros((xyz.shape[0], len(rot_names)), dtype=np.float32)
            for idx, attr_name in enumerate(rot_names):
                rots[:, idx] = np.asarray(plydata.elements[0][attr_name])
            if rots.shape[1] < expected_rot_dim:
                pad = expected_rot_dim - rots.shape[1]
                rots = np.concatenate([rots, np.zeros((xyz.shape[0], pad), dtype=np.float32)], axis=1)
                rots[:, 0] = 1.0
            elif rots.shape[1] > expected_rot_dim:
                rots = rots[:, :expected_rot_dim]

        device = self._xyz.device
        new_xyz = torch.tensor(xyz, dtype=torch.float, device=device)
        new_features_dc = torch.tensor(features_dc, dtype=torch.float, device=device).transpose(1, 2).contiguous()
        new_features_rest = torch.tensor(features_extra, dtype=torch.float, device=device).transpose(1, 2).contiguous()
        new_opacities = torch.tensor(opacities, dtype=torch.float, device=device)
        new_scaling = torch.tensor(scales, dtype=torch.float, device=device)
        new_rotation = torch.tensor(rots, dtype=torch.float, device=device)

        # Handle mask attribute (optional)
        if "mask" in prop_names:
             mask_vals = np.asarray(plydata.elements[0]["mask"])[..., np.newaxis]
             mask_tensor = torch.tensor(mask_vals, dtype=torch.float, device=device).clamp(1e-6, 1.0 - 1e-6)
             mask_logit = inverse_sigmoid(mask_tensor)
        else:
             mask_logit = inverse_sigmoid(0.01 * torch.ones((xyz.shape[0], 1), dtype=torch.float, device=device))
        
        new_mask_logit = mask_logit

        n_new = int(new_xyz.shape[0])
        if self.base_id is not None:
            self.base_id = torch.cat((self.base_id, self.base_id.new_full((n_new,), -1)))

        if self.optimizer is not None:
            d = {
                "xyz": new_xyz,
                "f_dc": new_features_dc,
                "f_rest": new_features_rest,
                "opacity": new_opacities,
                "scaling": new_scaling,
                "rotation": new_rotation,
                "mask": new_mask_logit,
            }
            optimizable_tensors = self.cat_tensors_to_optimizer(d)
            self._xyz = optimizable_tensors["xyz"]
            self._features_dc = optimizable_tensors["f_dc"]
            self._features_rest = optimizable_tensors["f_rest"]
            self._opacity = optimizable_tensors["opacity"]
            self._scaling = optimizable_tensors["scaling"]
            self._rotation = optimizable_tensors["rotation"]
            self._mask_logit = optimizable_tensors["mask"]

            if self.xyz_gradient_accum is not None and self.xyz_gradient_accum.numel() > 0:
                if self.xyz_gradient_accum.dim() == 2:
                    self.xyz_gradient_accum = torch.cat((self.xyz_gradient_accum, torch.zeros((n_new, self.xyz_gradient_accum.shape[1]), device=device)), dim=0)
                else:
                    self.xyz_gradient_accum = torch.cat((self.xyz_gradient_accum, torch.zeros((n_new,), device=device)), dim=0)
            else:
                self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device=device)

            if self.xyz_gradient_accum_abs is not None and self.xyz_gradient_accum_abs.numel() > 0:
                if self.xyz_gradient_accum_abs.dim() == 2:
                    self.xyz_gradient_accum_abs = torch.cat((self.xyz_gradient_accum_abs, torch.zeros((n_new, self.xyz_gradient_accum_abs.shape[1]), device=device)), dim=0)
                else:
                    self.xyz_gradient_accum_abs = torch.cat((self.xyz_gradient_accum_abs, torch.zeros((n_new,), device=device)), dim=0)
            else:
                self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device=device)

            if self.denom is not None and self.denom.numel() > 0:
                if self.denom.dim() == 2:
                    self.denom = torch.cat((self.denom, torch.zeros((n_new, self.denom.shape[1]), device=device)), dim=0)
                else:
                    self.denom = torch.cat((self.denom, torch.zeros((n_new,), device=device)), dim=0)
            else:
                self.denom = torch.zeros((self.get_xyz.shape[0], 1), device=device)

            if self.max_radii2D is not None and self.max_radii2D.numel() > 0:
                if self.max_radii2D.dim() == 2:
                    self.max_radii2D = torch.cat((self.max_radii2D, torch.zeros((n_new, self.max_radii2D.shape[1]), device=device)), dim=0)
                else:
                    self.max_radii2D = torch.cat((self.max_radii2D, torch.zeros((n_new,), device=device)), dim=0)
            else:
                self.max_radii2D = torch.zeros((self.get_xyz.shape[0],), device=device)

            if self.tmp_radii is not None and self.tmp_radii.numel() > 0:
                self.tmp_radii = torch.cat((self.tmp_radii, torch.zeros((n_new,), device=device)), dim=0)

            if self.freeze_mask is not None:
                self.freeze_mask = torch.cat((self.freeze_mask, torch.zeros((n_new,), dtype=torch.bool, device=device)), dim=0)
            if self.comp_id is not None:
                self.comp_id = torch.cat((self.comp_id, torch.zeros((n_new,), dtype=self.comp_id.dtype, device=self.comp_id.device)), dim=0)
        else:
            xyz_grad = bool(getattr(self._xyz, "requires_grad", False))
            fdc_grad = bool(getattr(self._features_dc, "requires_grad", False))
            frest_grad = bool(getattr(self._features_rest, "requires_grad", False))
            op_grad = bool(getattr(self._opacity, "requires_grad", False))
            sc_grad = bool(getattr(self._scaling, "requires_grad", False))
            rot_grad = bool(getattr(self._rotation, "requires_grad", False))
            mask_grad = bool(getattr(self._mask_logit, "requires_grad", True))

            self._xyz = nn.Parameter(torch.cat((self._xyz.detach(), new_xyz), dim=0).requires_grad_(xyz_grad))
            self._features_dc = nn.Parameter(torch.cat((self._features_dc.detach(), new_features_dc), dim=0).requires_grad_(fdc_grad))
            self._features_rest = nn.Parameter(torch.cat((self._features_rest.detach(), new_features_rest), dim=0).requires_grad_(frest_grad))
            self._opacity = nn.Parameter(torch.cat((self._opacity.detach(), new_opacities), dim=0).requires_grad_(op_grad))
            self._scaling = nn.Parameter(torch.cat((self._scaling.detach(), new_scaling), dim=0).requires_grad_(sc_grad))
            self._rotation = nn.Parameter(torch.cat((self._rotation.detach(), new_rotation), dim=0).requires_grad_(rot_grad))
            self._mask_logit = nn.Parameter(torch.cat((self._mask_logit.detach(), new_mask_logit), dim=0).requires_grad_(mask_grad))

            if self.freeze_mask is not None:
                self.freeze_mask = torch.cat((self.freeze_mask, torch.zeros((n_new,), dtype=torch.bool, device=device)), dim=0)

    @torch.no_grad()
    def reset_opacity(self, maximum=0.01, *, preserve_frozen=True):
        opacity = self.get_opacity
        capped = opacity.clamp_max(maximum)
        if preserve_frozen and self.freeze_mask is not None:
            capped = torch.where(self.freeze_mask.view(-1, 1), opacity, capped)
        logits = self.inverse_opacity_activation(capped)
        self._opacity = self.replace_tensor_to_optimizer(logits, 'opacity')['opacity']

    def load_ply(self, path, device='cuda'):
        plydata = PlyData.read(path)

        props = plydata.elements[0].properties
        prop_names = {p.name for p in props}

        xyz = np.stack(
            (
                np.asarray(plydata.elements[0]["x"]),
                np.asarray(plydata.elements[0]["y"]),
                np.asarray(plydata.elements[0]["z"]),
            ),
            axis=1,
        )

        if "opacity" in prop_names:
            opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]
        else:
            opacities = (0.01 * np.ones((xyz.shape[0], 1), dtype=np.float32))

        if all(k in prop_names for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
            features_dc = np.zeros((xyz.shape[0], 3, 1), dtype=np.float32)
            features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
            features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
            features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])
        else:
            features_dc = np.zeros((xyz.shape[0], 3, 1), dtype=np.float32)

        extra_f_names = [p.name for p in props if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
        expected_extra = 3 * ((self.max_sh_degree + 1) ** 2 - 1)
        if len(extra_f_names) == 0:
            features_extra = np.zeros((xyz.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1), dtype=np.float32)
        else:
            features_extra_flat = np.zeros((xyz.shape[0], len(extra_f_names)), dtype=np.float32)
            for idx, attr_name in enumerate(extra_f_names):
                features_extra_flat[:, idx] = np.asarray(plydata.elements[0][attr_name])
            if features_extra_flat.shape[1] < expected_extra:
                pad = expected_extra - features_extra_flat.shape[1]
                features_extra_flat = np.concatenate(
                    [features_extra_flat, np.zeros((xyz.shape[0], pad), dtype=np.float32)], axis=1
                )
            elif features_extra_flat.shape[1] > expected_extra:
                features_extra_flat = features_extra_flat[:, :expected_extra]
            features_extra = features_extra_flat.reshape((features_extra_flat.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in props if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
        expected_scale_dim = 3
        if len(scale_names) == 0:
            scales = np.zeros((xyz.shape[0], expected_scale_dim), dtype=np.float32)
        else:
            scales = np.zeros((xyz.shape[0], len(scale_names)), dtype=np.float32)
            for idx, attr_name in enumerate(scale_names):
                scales[:, idx] = np.asarray(plydata.elements[0][attr_name])
            if scales.shape[1] < expected_scale_dim:
                pad = expected_scale_dim - scales.shape[1]
                scales = np.concatenate([scales, np.zeros((xyz.shape[0], pad), dtype=np.float32)], axis=1)
            elif scales.shape[1] > expected_scale_dim:
                scales = scales[:, :expected_scale_dim]

        rot_names = [p.name for p in props if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
        expected_rot_dim = 4
        if len(rot_names) == 0:
            rots = np.zeros((xyz.shape[0], expected_rot_dim), dtype=np.float32)
            rots[:, 0] = 1.0
        else:
            rots = np.zeros((xyz.shape[0], len(rot_names)), dtype=np.float32)
            for idx, attr_name in enumerate(rot_names):
                rots[:, idx] = np.asarray(plydata.elements[0][attr_name])
            if rots.shape[1] < expected_rot_dim:
                pad = expected_rot_dim - rots.shape[1]
                rots = np.concatenate([rots, np.zeros((xyz.shape[0], pad), dtype=np.float32)], axis=1)
                rots[:, 0] = 1.0
            elif rots.shape[1] > expected_rot_dim:
                rots = rots[:, :expected_rot_dim]

        def parameter(values):
            return nn.Parameter(torch.tensor(values, dtype=torch.float, device=device).contiguous())

        self._xyz = parameter(xyz)
        self._features_dc = parameter(features_dc.transpose(0, 2, 1))
        self._features_rest = parameter(features_extra.transpose(0, 2, 1))
        self._opacity = parameter(opacities)
        self._scaling = parameter(scales)
        self._rotation = parameter(rots)
        if 'mask' in prop_names:
            mask = torch.tensor(np.asarray(plydata.elements[0]['mask']), dtype=torch.float, device=device)[:, None]
        else:
            mask = self._xyz.new_full((len(xyz), 1), 0.01)
        self._mask_logit = nn.Parameter(torch.logit(mask, eps=1e-6))
        self.freeze_mask = self.comp_id = self.base_id = None
        self.max_radii2D = self._xyz.new_zeros(len(xyz))
        self.xyz_gradient_accum = self._xyz.new_zeros(len(xyz), 1)
        self.xyz_gradient_accum_abs = self._xyz.new_zeros(len(xyz), 1)
        self.denom = self._xyz.new_zeros(len(xyz), 1)

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                old_param = group["params"][0]
                stored_state = self.optimizer.state.get(old_param, None)
                if stored_state is None:
                    stored_state = {}

                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)
                step = stored_state.get("step", None)
                if not isinstance(step, torch.Tensor):
                    step = None
                if step is None or step.device.type != "cpu" or step.dtype not in (torch.float32, torch.float64):
                    stored_state["step"] = torch.zeros((), dtype=torch.float32, device="cpu")

                if old_param in self.optimizer.state:
                    del self.optimizer.state[old_param]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        
        # Case 1: Training mode with optimizer
        if self.optimizer is not None:
            optimizers = [self.optimizer]
            if self.shoptimizer: optimizers.append(self.shoptimizer)

            for opt in optimizers:
                for group in opt.param_groups:
                    stored_state = opt.state.get(group['params'][0], None)
                    if stored_state is not None:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                        del opt.state[group['params'][0]]
                        group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                        opt.state[group['params'][0]] = stored_state

                        optimizable_tensors[group["name"]] = group["params"][0]
                    else:
                        group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                        optimizable_tensors[group["name"]] = group["params"][0]
        
        # Case 2: Inference/Render mode without optimizer
        else:
            optimizable_tensors["xyz"] = nn.Parameter(self._xyz[mask].requires_grad_(True))
            optimizable_tensors["f_dc"] = nn.Parameter(self._features_dc[mask].requires_grad_(True))
            optimizable_tensors["f_rest"] = nn.Parameter(self._features_rest[mask].requires_grad_(True))
            optimizable_tensors["opacity"] = nn.Parameter(self._opacity[mask].requires_grad_(True))
            optimizable_tensors["scaling"] = nn.Parameter(self._scaling[mask].requires_grad_(True))
            optimizable_tensors["rotation"] = nn.Parameter(self._rotation[mask].requires_grad_(True))
            optimizable_tensors["mask"] = nn.Parameter(self._mask_logit[mask].requires_grad_(True))
            
        return optimizable_tensors

    def prune_points(self, mask):
        if self.freeze_mask is not None:
            # Ensure we don't prune frozen points
            mask = torch.logical_and(mask, ~self.freeze_mask)
            
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._mask_logit = optimizable_tensors["mask"]

        if self.xyz_gradient_accum.device == valid_points_mask.device and self.xyz_gradient_accum.numel() > 0:
            self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
            self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[valid_points_mask]
            self.denom = self.denom[valid_points_mask]
            self.max_radii2D = self.max_radii2D[valid_points_mask]

        if self.tmp_radii is not None and self.tmp_radii.device == valid_points_mask.device:
            self.tmp_radii = self.tmp_radii[valid_points_mask]
            
        if self.base_id is not None:
            self.base_id = self.base_id[valid_points_mask]
        if self.freeze_mask is not None:
            self.freeze_mask = self.freeze_mask[valid_points_mask]
        if self.comp_id is not None:
            if self.comp_id.device != valid_points_mask.device:
                self.comp_id = self.comp_id.to(valid_points_mask.device)
            self.comp_id = self.comp_id[valid_points_mask]

    def reorder_points(self, perm):
        device = self._xyz.device
        if perm.device != device:
            perm = perm.to(device)
        with torch.no_grad():
            self._xyz = nn.Parameter(self._xyz[perm].requires_grad_(True))
            self._features_dc = nn.Parameter(self._features_dc[perm].requires_grad_(True))
            self._features_rest = nn.Parameter(self._features_rest[perm].requires_grad_(True))
            self._opacity = nn.Parameter(self._opacity[perm].requires_grad_(True))
            self._scaling = nn.Parameter(self._scaling[perm].requires_grad_(True))
            self._rotation = nn.Parameter(self._rotation[perm].requires_grad_(True))
            self._mask_logit = nn.Parameter(self._mask_logit[perm].requires_grad_(True))

        if self.max_radii2D is not None and self.max_radii2D.numel() > 0:
            self.max_radii2D = self.max_radii2D[perm]
        if self.xyz_gradient_accum is not None and self.xyz_gradient_accum.numel() > 0:
            self.xyz_gradient_accum = self.xyz_gradient_accum[perm]
        if self.xyz_gradient_accum_abs is not None and self.xyz_gradient_accum_abs.numel() > 0:
            self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[perm]
        if self.denom is not None and self.denom.numel() > 0:
            self.denom = self.denom[perm]
        if self.tmp_radii is not None and self.tmp_radii.numel() > 0:
            self.tmp_radii = self.tmp_radii[perm]
        if self.base_id is not None:
            self.base_id = self.base_id[perm]
        if self.freeze_mask is not None:
            self.freeze_mask = self.freeze_mask[perm]
        if self.comp_id is not None:
            if self.comp_id.device != perm.device:
                self.comp_id = self.comp_id.to(perm.device)
            self.comp_id = self.comp_id[perm]

        self.optimizer = None
        self.shoptimizer = None

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        optimizers = [self.optimizer]
        if self.shoptimizer: optimizers.append(self.shoptimizer)

        for opt in optimizers:
            for group in opt.param_groups:
                assert len(group["params"]) == 1
                extension_tensor = tensors_dict[group["name"]]
                stored_state = opt.state.get(group['params'][0], None)
                if stored_state is not None:

                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                    stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                    del opt.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                    opt.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_mask_logit, new_tmp_radii, new_comp_id=None):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation,
        "mask": new_mask_logit}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._mask_logit = optimizable_tensors["mask"]

        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.xyz_gradient_accum = self.get_xyz.new_zeros((len(self.get_xyz), 1))
        self.xyz_gradient_accum_abs = self.get_xyz.new_zeros((len(self.get_xyz), 1))  # abs
        self.denom = self.get_xyz.new_zeros((len(self.get_xyz), 1))
        self.max_radii2D = self.get_xyz.new_zeros(len(self.get_xyz))

        if self.base_id is not None:
            self.base_id = torch.cat((self.base_id, self.base_id.new_full((len(new_xyz),), -1)))
        if self.freeze_mask is not None:
            new_mask = self.freeze_mask.new_zeros(new_xyz.shape[0])
            self.freeze_mask = torch.cat((self.freeze_mask, new_mask))
        if self.comp_id is not None:
            if new_comp_id is None:
                new_comp_id = torch.zeros((new_xyz.shape[0],), dtype=self.comp_id.dtype, device=self.comp_id.device)
            if new_comp_id.device != self.comp_id.device:
                new_comp_id = new_comp_id.to(self.comp_id.device)
            self.comp_id = torch.cat((self.comp_id, new_comp_id.to(dtype=self.comp_id.dtype)), dim=0)

    def densify_and_split_fastgs(self, metric_mask, filter, N=2):
        n_init_points = self.get_xyz.shape[0]

        selected_pts_mask = metric_mask.new_zeros(n_init_points)
        mask = torch.logical_and(metric_mask, filter)
        selected_pts_mask[:mask.shape[0]] = mask

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means = torch.zeros_like(stds)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_mask_logit = self._mask_logit[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)
        new_comp_id = None
        if self.comp_id is not None:
            new_comp_id = self.comp_id[selected_pts_mask].repeat(N)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_mask_logit, new_tmp_radii, new_comp_id=new_comp_id)

        prune_filter = torch.cat((selected_pts_mask, selected_pts_mask.new_zeros(len(new_xyz))))
        self.prune_points(prune_filter)

    def densify_and_clone_fastgs(self, metric_mask, filter):
        selected_pts_mask = torch.logical_and(metric_mask, filter)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_mask_logit = self._mask_logit[selected_pts_mask]
        new_tmp_radii = self.tmp_radii[selected_pts_mask]
        new_comp_id = None
        if self.comp_id is not None:
            new_comp_id = self.comp_id[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_mask_logit, new_tmp_radii, new_comp_id=new_comp_id)

    def densify_and_prune_fastgs(self, max_screen_size, min_opacity, extent, radii, args, importance_score = None, pruning_score = None, active_mask=None):
        
        ''' 
            Densification and Pruning based on FastGS criteria:
            1.  The gaussians candidate for densification are selected based on the gradient of their position first.
            2.  Then, based on their average metric score (computed over multiple sampled views), they are either densified (cloned) or split.
                This is our main contribution compared to the vanilla 3DGS.
            3.  Finally, gaussians with low opacity or very large size are pruned.
        '''
        grad_vars = self.xyz_gradient_accum / self.denom
        grad_vars[grad_vars.isnan()] = 0.0
        self.tmp_radii = radii

        grads_abs = self.xyz_gradient_accum_abs / self.denom
        grads_abs[grads_abs.isnan()] = 0.0

        grad_qualifiers = torch.where(torch.norm(grad_vars, dim=-1) >= args.grad_thresh, True, False)
        grad_qualifiers_abs = torch.where(torch.norm(grads_abs, dim=-1) >= args.grad_abs_thresh, True, False)
        clone_qualifiers = torch.max(self.get_scaling, dim=1).values <= args.dense*extent
        split_qualifiers = torch.max(self.get_scaling, dim=1).values > args.dense*extent

        all_clones = torch.logical_and(clone_qualifiers, grad_qualifiers)
        all_splits = torch.logical_and(split_qualifiers, grad_qualifiers_abs)

        if active_mask is not None:
            if active_mask.device != all_clones.device:
                active_mask = active_mask.to(all_clones.device)
            if active_mask.shape[0] < all_clones.shape[0]:
                pad = torch.ones((all_clones.shape[0] - active_mask.shape[0],), device=active_mask.device, dtype=torch.bool)
                active_mask = torch.cat([active_mask, pad], dim=0)
            elif active_mask.shape[0] > all_clones.shape[0]:
                active_mask = active_mask[:all_clones.shape[0]]
            all_clones = torch.logical_and(all_clones, active_mask)
            all_splits = torch.logical_and(all_splits, active_mask)

        # This is our multi-view consisent metric for densification
        # We use this metric to further filter the candidates for densification, which is similar to taming 3dgs.
        metric_mask = importance_score > 5
        if active_mask is not None:
            metric_mask = torch.logical_and(metric_mask, active_mask[:metric_mask.shape[0]])

        self.densify_and_clone_fastgs(metric_mask, all_clones)
        self.densify_and_split_fastgs(metric_mask, all_splits)

        prune_mask = (self.get_opacity < min_opacity).reshape(-1)
        if max_screen_size:
            prune_mask |= self.max_radii2D > max_screen_size
            prune_mask |= self.get_scaling.max(dim=1).values > 0.1 * extent
        # FastGS applies the pre-split scores positionally, padding the new tail.
        # Frozen rows are protected at removal time by prune_points.
        if active_mask is not None:
            active_mask = torch.nn.functional.pad(active_mask, (0, len(prune_mask) - len(active_mask)), value=True)
            prune_mask &= active_mask
        remove_budget = int(prune_mask.sum()) // 2
        if remove_budget:
            weights = torch.zeros(len(prune_mask), dtype=torch.float32, device='cpu')
            scores = 1 - pruning_score.reshape(-1)
            weights[:len(scores)] = 1 / (1e-6 + scores)
            if active_mask is not None:
                weights[~active_mask.cpu()] = 0.
            selected = torch.zeros_like(prune_mask)
            selected[torch.multinomial(weights, remove_budget, replacement=False)] = True
            self.prune_points(prune_mask & selected)

        self.reset_opacity(maximum=0.8, preserve_frozen=False)
        self.tmp_radii = None

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.accumulate_gradients(viewspace_point_tensor.grad, update_filter)

    def accumulate_gradients(self, grad, visible):
        self.xyz_gradient_accum[visible] += torch.norm(grad[visible, :2], dim=-1, keepdim=True)
        self.xyz_gradient_accum_abs[visible] += torch.norm(grad[visible, 2:], dim=-1, keepdim=True)
        self.denom[visible] += 1

    def final_prune_fastgs(self, min_opacity, pruning_score = None, active_mask=None):
        """Final-stage pruning: remove Gaussians based on opacity and multi-view consistency.
        In the final stage we remove Gaussians that have low opacity or that are flagged by
        our multi-view reconstruction consistency metric (provided as `pruning_score`)."""
        prune_mask = (self.get_opacity < min_opacity).squeeze() 
        scores_mask = pruning_score > 0.9
        final_prune = torch.logical_or(prune_mask, scores_mask)
        if active_mask is not None:
            if active_mask.device != final_prune.device:
                active_mask = active_mask.to(final_prune.device)
            if active_mask.shape[0] < final_prune.shape[0]:
                pad = torch.ones((final_prune.shape[0] - active_mask.shape[0],), device=active_mask.device, dtype=torch.bool)
                active_mask = torch.cat([active_mask, pad], dim=0)
            elif active_mask.shape[0] > final_prune.shape[0]:
                active_mask = active_mask[:final_prune.shape[0]]
            final_prune = torch.logical_and(final_prune, active_mask)
            active_count = int(active_mask.sum().item())
            if active_count > 0:
                pruned_active = int(final_prune[active_mask].sum().item())
                if pruned_active >= active_count:
                    active_indices = torch.where(active_mask)[0]
                    op = self.get_opacity.squeeze()
                    keep_local = torch.argmax(op[active_indices])
                    keep_idx = active_indices[keep_local]
                    final_prune[active_mask] = True
                    final_prune[keep_idx] = False
        self.prune_points(final_prune)
