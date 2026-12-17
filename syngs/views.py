"""Camera loading shared by detection, training and historical rendering."""

import os
import random

from scene.dataset_readers import sceneLoadTypeCallbacks
from utils.camera_utils import cameraList_from_camInfos


def load_views(dataset, images, timestep, *, shuffle=False, train_only=False):
    options = dict(timestep=timestep, num_timesteps=dataset.num_timesteps,
                   split_mode=None if dataset.split_mode == 'auto' else dataset.split_mode)
    path = dataset.source_path
    if os.path.isdir(os.path.join(path, 'sparse')):
        info = sceneLoadTypeCallbacks['Colmap'](path, images, dataset.eval, **options)
    else:
        if not os.path.isfile(os.path.join(path, images, 'transforms_train.json')) and images != 'images':
            raise FileNotFoundError(f'Missing {images}/transforms_train.json in {path}')
        info = sceneLoadTypeCallbacks['Blender'](path, dataset.white_background, dataset.eval, images, **options)
    if not info.train_cameras:
        raise ValueError(f'No training views for {path}/{images}, timestep {timestep}')
    if shuffle:
        random.shuffle(info.train_cameras)
    train = cameraList_from_camInfos(info.train_cameras, 1.0, dataset)
    test = [] if train_only else cameraList_from_camInfos(info.test_cameras or [], 1.0, dataset)
    names = [camera.image_name for camera in train + test]
    if len(set(names)) != len(names):
        raise ValueError(f'Duplicate view names for {images}, timestep {timestep}')
    return train, test


def stage_views(dataset, schedule, time, *, order=None):
    """Use dataset order for detection, or restore a recorded training permutation."""
    if time == 0:
        views = load_views(dataset, dataset.images, dataset.timestep)
    else:
        step = schedule[time - 1]
        views = load_views(dataset, step['images'], step['timestep'])
    if order is not None:
        for cameras, names in zip(views, order):
            by_name = {camera.image_name: camera for camera in cameras}
            if len(names) != len(cameras) or set(names) != by_name.keys():
                raise ValueError(f'T{time} cameras changed since the checkpoint')
            cameras[:] = [by_name[name] for name in names]
    return views
