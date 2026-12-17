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

import os
import random
import json
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True,
                 resolution_scales=[1.0], *, export_inputs=True):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        split_mode = args.split_mode if hasattr(args, 'split_mode') else "auto"
        if os.path.exists(os.path.join(args.source_path, "sparse")):
            # Pass timestep arg to Colmap loader
            timestep = args.timestep if hasattr(args, 'timestep') else -1
            num_timesteps = args.num_timesteps if hasattr(args, 'num_timesteps') else -1
            scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval, timestep=timestep, split_mode=None if split_mode == "auto" else split_mode, num_timesteps=num_timesteps)
        elif any(os.path.isfile(os.path.join(args.source_path, folder, 'transforms_train.json'))
                 for folder in ('', args.images, 'images/t0')):
            print("Found transforms_train.json file, assuming Blender data set!")
            timestep = args.timestep if hasattr(args, 'timestep') else -1
            num_timesteps = args.num_timesteps if hasattr(args, 'num_timesteps') else -1
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval, args.images,
                                                            timestep=timestep, split_mode=None if split_mode == "auto" else split_mode,
                                                            num_timesteps=num_timesteps)
        else:
            raise ValueError(f'No COLMAP or Blender scene at {args.source_path}')

        if not scene_info.train_cameras:
            raise ValueError(f'No training views for {args.images}, timestep {args.timestep}')
        if not self.loaded_iter and scene_info.point_cloud is None:
            raise ValueError(f'Cannot load initial point cloud from {scene_info.ply_path}')
        if not self.loaded_iter and export_inputs:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
        
        # If we have a freeze_mask, also save the split version
        # if self.gaussians.freeze_mask is not None:
        #      self.gaussians.save_ply_split(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
