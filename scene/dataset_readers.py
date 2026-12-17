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
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str

def _load_transforms_dict(transforms_path: str, transformsfile: str):
    full_path = os.path.join(transforms_path, transformsfile)
    if not os.path.exists(full_path):
        return None, None
    with open(full_path) as json_file:
        contents = json.load(json_file)
    frames = contents.get("frames", [])
    mats = {}
    for frame in frames:
        file_path = frame.get("file_path", None)
        if not isinstance(file_path, str):
            continue
        key = os.path.splitext(file_path)[0]
        mat = frame.get("transform_matrix", None)
        if mat is None:
            continue
        mats[key] = np.array(mat, dtype=np.float64)
    return contents, mats

def _mean_rotation(rotations: list):
    if len(rotations) == 0:
        return None
    m = np.zeros((3, 3), dtype=np.float64)
    for r in rotations:
        m += r
    u, _s, vt = np.linalg.svd(m)
    r_mean = u @ vt
    if np.linalg.det(r_mean) < 0:
        u[:, -1] *= -1
        r_mean = u @ vt
    return r_mean

def _compute_pose_alignment(base_mats: dict, target_mats: dict, min_shared: int = 3):
    shared = [k for k in target_mats.keys() if k in base_mats]
    if len(shared) < min_shared:
        return None, 0
    rotations = []
    translations = []
    for k in shared:
        a = base_mats[k]
        b = target_mats[k]
        if a.shape != (4, 4) or b.shape != (4, 4):
            continue
        try:
            x = a @ np.linalg.inv(b)
        except np.linalg.LinAlgError:
            continue
        rotations.append(x[:3, :3])
        translations.append(x[:3, 3])
    if len(rotations) < min_shared:
        return None, 0
    r_mean = _mean_rotation(rotations)
    if r_mean is None:
        return None, 0
    t_mean = np.mean(np.stack(translations, axis=0), axis=0)
    align = np.eye(4, dtype=np.float64)
    align[:3, :3] = r_mean
    align[:3, 3] = t_mean
    return align, len(rotations)

def getNerfppNorm(cam_info):
    if not cam_info:
        raise ValueError('No registered camera images found. Check the scene and image paths.')

    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def _getNerfppNormFromC2W(c2w_mats: list):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []
    for c2w in c2w_mats:
        if c2w is None or c2w.shape != (4, 4):
            continue
        cam_centers.append(c2w[:3, 3:4])
    if len(cam_centers) == 0:
        return {"translate": np.array([0.0, 0.0, 0.0]), "radius": 1.0}
    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1
    translate = -center
    return {"translate": translate, "radius": radius}

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE, SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        if not os.path.exists(image_path) and not os.path.isabs(extr.name) and '..' not in Path(extr.name).parts:
            image_path = os.path.join(images_folder, extr.name)
        if not os.path.exists(image_path):
            continue

        # Preserve subfolder in image_name so timestep filtering works (e.g. WAT)
        rel = os.path.relpath(image_path, images_folder)
        image_name = rel.rsplit(".", 1)[0]  # strip extension, keep subdir
        image = Image.open(image_path)

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                              image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readColmapSceneInfo(path, images, eval, llffhold=8, timestep=-1, split_mode=None, num_timesteps=-1):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    # WAT: images live in IMG_xxxx/ subfolders; each subfolder = one timestep.
    if split_mode == "wat":
        images_root = os.path.join(path, reading_dir)
        all_folders = sorted(d for d in os.listdir(images_root)
                             if d.startswith('IMG_') and os.path.isdir(os.path.join(images_root, d)))
        if num_timesteps > 0:
            all_folders = all_folders[:num_timesteps]
        print(f"[Dataset] WAT: using {len(all_folders)} timestep folders: {all_folders}")
        if timestep >= 0 and timestep < len(all_folders):
            selected = all_folders[timestep]
            cam_infos = [c for c in cam_infos if c.image_name.startswith(selected + "/")]
            print(f"[Dataset] WAT T{timestep}: folder '{selected}', {len(cam_infos)} images")
        elif timestep == -1:
            valid = set(all_folders)
            cam_infos = [c for c in cam_infos if c.image_name.split("/")[0] in valid]
            print(f"[Dataset] WAT all: {len(cam_infos)} images across {len(all_folders)} folders")
        else:
            raise ValueError(f'WAT timestep {timestep} out of range for {len(all_folders)} folders')
    elif timestep != -1 and split_mode != "paslcd":
        print(f"[Dataset] Filtering by timestep {timestep} (day_{timestep})")
        import re
        day = re.compile(rf'day_{timestep}(?!\d)')
        cam_infos = [c for c in cam_infos if day.search(c.image_name)]
        print(f"[Dataset] Found {len(cam_infos)} images for timestep {timestep}")

    if eval:
        train_cam_infos = []
        test_cam_infos = []

        # Determine effective split_mode if not explicitly provided
        if split_mode is None:
            if timestep == 0:
                split_mode = "all_train"
            else:
                split_mode = "llff"

        if split_mode == "all_train":
            print("[Dataset] Split mode: all_train (no test set)")
            train_cam_infos = cam_infos
            test_cam_infos = []

        elif split_mode == "llff":
            print(f"[Dataset] Split mode: llff holdout (every {llffhold}th image → test)")
            test_cam_infos  = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
            train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]

        elif split_mode == "filename":
            # Split by "_test_" substring in filename
            print("[Dataset] Split mode: filename (_test_ → test set)")
            for c in cam_infos:
                if "_test_" in c.image_name:
                    test_cam_infos.append(c)
                else:
                    train_cam_infos.append(c)
            if len(test_cam_infos) == 0:
                print("[Dataset] Warning: no '_test_' images found, falling back to LLFF holdout.")
                test_cam_infos  = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
                train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]

        elif split_mode == "paslcd":
            # PASLCD convention:
            #   non-_test_ images = T0 (reference/past scene)
            #   _test_ images     = T1 (changed/new scene)
            #   T0 phase (timestep==0): non-_test_ → train, no test set
            #   T1 phase (timestep==1): _test_ → train, non-_test_ → test
            #   timestep==-1: _test_ train + non-_test_ test (T1 view)
            t0_cams = [c for c in cam_infos if "_test_" not in c.image_name]
            t1_cams = [c for c in cam_infos if "_test_" in c.image_name]
            if timestep == 0:
                print(f"[Dataset] PASLCD T0: {len(t0_cams)} non-_test_ images → train set (T0 reference)")
                train_cam_infos = t0_cams
                test_cam_infos  = []
            elif timestep == 1:
                print(f"[Dataset] PASLCD T1: {len(t1_cams)} train (_test_), {len(t0_cams)} test (non-_test_)")
                train_cam_infos = t1_cams
                test_cam_infos  = t0_cams
            else:
                # timestep == -1: T1 train + T0 test
                print(f"[Dataset] PASLCD all: {len(t1_cams)} train (_test_), {len(t0_cams)} test (non-_test_)")
                train_cam_infos = t1_cams
                test_cam_infos  = t0_cams
            if len(train_cam_infos) + len(test_cam_infos) == 0:
                print("[Dataset] Warning: PASLCD found 0 images, falling back to LLFF holdout.")
                test_cam_infos  = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
                train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]

        elif split_mode == "wat":
            print(f"[Dataset] WAT split: llff holdout (every {llffhold}th image → test)")
            test_cam_infos  = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
            train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]

        else:
            print(f"[Dataset] Warning: unknown split_mode '{split_mode}', using LLFF holdout.")
            test_cam_infos  = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
            train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]

    else:
        if split_mode == "paslcd":
            t0_cams = [c for c in cam_infos if "_test_" not in c.image_name]
            t1_cams = [c for c in cam_infos if "_test_" in c.image_name]
            if timestep == 0:
                print(f"[Dataset] PASLCD T0: {len(t0_cams)} non-_test_ images → train set (T0 reference)")
                train_cam_infos = t0_cams
            elif timestep == 1:
                print(f"[Dataset] PASLCD T1: {len(t1_cams)} train (_test_)")
                train_cam_infos = t1_cams
            else:
                train_cam_infos = t1_cams
            test_cam_infos = []
        else:
            train_cam_infos = cam_infos
            test_cam_infos = []

    # CRITICAL: If we are in T1 (timestep=1), we MUST include T0 cameras for normalization consistency!
    # But since we filtered them out, we need to re-read or cache them?
    # Actually, we can just read all, compute norm, THEN filter.
    # But re-reading is cleaner to avoid holding memory.
    # Wait, readColmapCameras reads ALL.
    
    # Let's refactor: Calculate normalization on ALL cameras BEFORE filtering?
    # Or load T0 specifically if we are in T1.
    
    # Simpler approach:
    # 1. Read all cams (already done: cam_infos_unsorted)
    # 2. Compute Norm on all valid cams (T0 + T1)
    # 3. Apply timestep filter for output train/test lists.
    
    all_valid_cams = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
    # Filter out garbage if needed, but assuming all in images folder are valid
    
    nerf_normalization = getNerfppNorm(all_valid_cams)
    print(f"[Dataset] Computed normalization from {len(all_valid_cams)} total images (T0+T1)")

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = float(contents["camera_angle_x"])

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            file_path = frame.get("file_path", None)
            if not isinstance(file_path, str):
                continue

            if Path(file_path).suffix == "" and extension:
                file_path = file_path + extension

            cam_name = file_path if os.path.isabs(file_path) else os.path.join(path, file_path)

            c2w = np.array(frame["transform_matrix"], dtype=np.float32)
            c2w[:3, 1:3] *= -1

            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])
            T = w2c[:3, 3]

            image_path = cam_name
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))
            bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])
            norm_data = im_data / 255.0
            arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr * 255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))
            
    return cam_infos

def readCamerasFromTransformsAligned(path, transformsfile, white_background, extension=".png", align_to_path=None, align_to_transformsfile="transforms_train.json"):
    if align_to_path is None:
        return readCamerasFromTransforms(path, transformsfile, white_background, extension)

    _base_contents, base_mats = _load_transforms_dict(align_to_path, align_to_transformsfile)
    _target_contents, target_mats = _load_transforms_dict(path, transformsfile)
    if base_mats is None or target_mats is None:
        return readCamerasFromTransforms(path, transformsfile, white_background, extension)

    align, n_used = _compute_pose_alignment(base_mats, target_mats)
    if align is None or n_used == 0:
        return readCamerasFromTransforms(path, transformsfile, white_background, extension)

    cam_infos = []
    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = float(contents["camera_angle_x"])
        frames = contents["frames"]
        print(f"[Dataset] Aligning {os.path.relpath(path, align_to_path)} to {os.path.basename(align_to_path) or align_to_path} using {n_used} shared frames")
        for idx, frame in enumerate(frames):
            file_path = frame.get("file_path", None)
            if not isinstance(file_path, str):
                continue
            if Path(file_path).suffix == "" and extension:
                file_path = file_path + extension
            cam_name = file_path if os.path.isabs(file_path) else os.path.join(path, file_path)
            image_path = cam_name
            if not os.path.exists(image_path):
                if image_path.endswith(extension + extension):
                    image_path = image_path[:-len(extension)]
                elif not os.path.exists(image_path):
                    print(f"Warning: Image {image_path} not found, skipping.")
                    continue
            image_name = Path(image_path).stem

            c2w = np.array(frame["transform_matrix"], dtype=np.float64)
            c2w = (align @ c2w).astype(np.float32)
            c2w[:3, 1:3] *= -1
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])
            T = w2c[:3, 3]

            image = Image.open(image_path)
            im_data = np.array(image.convert("RGBA"))
            bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])
            norm_data = im_data / 255.0
            arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr * 255.0, dtype=np.byte), "RGB")
            W = image.size[0]
            H = image.size[1]
            FovY = focal2fov(fov2focal(fovx, W), H)
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=W, height=H))
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, images_dir="images", extension=".png",
                          timestep=-1, split_mode=None, num_timesteps=-1):
    dataset_path = path
    if images_dir and images_dir != "images":
        candidate = os.path.join(path, str(images_dir))
        if os.path.exists(os.path.join(candidate, "transforms_train.json")):
            dataset_path = candidate
    if not os.path.exists(os.path.join(dataset_path, "transforms_train.json")) and os.path.exists(os.path.join(path, "images/t0/transforms_train.json")):
        dataset_path = os.path.join(path, "images/t0")

    print("Reading Training Transforms")
    all_train_cam_infos = readCamerasFromTransforms(dataset_path, "transforms_train.json", white_background, extension)
    test_cam_infos = []
    test_json = os.path.join(dataset_path, "transforms_test.json")
    if os.path.exists(test_json):
        print("Reading Test Transforms")
        test_cam_infos = readCamerasFromTransforms(dataset_path, "transforms_test.json", white_background, extension)
    elif eval:
        llffhold = 8
        test_cam_infos = [c for idx, c in enumerate(all_train_cam_infos) if idx % llffhold == 0]
        all_train_cam_infos = [c for idx, c in enumerate(all_train_cam_infos) if idx % llffhold != 0]

    # Blender's train/r_0 and test/r_0 must not share a mask or a cached render.
    train_names = {cam.image_name for cam in all_train_cam_infos}
    if any(cam.image_name in train_names for cam in test_cam_infos):
        test_cam_infos = [cam._replace(image_name='test/' + cam.image_name) for cam in test_cam_infos]

    # Uniform timestep split: divide training images into num_timesteps groups
    if split_mode == "blender_cl" and num_timesteps > 0 and timestep >= 0:
        n = len(all_train_cam_infos)
        chunk = max(1, n // num_timesteps)
        start = timestep * chunk
        end = start + chunk if timestep < num_timesteps - 1 else n
        train_cam_infos = all_train_cam_infos[start:end]
        print(f"[Dataset] Blender CL T{timestep}: images [{start}:{end}] ({len(train_cam_infos)}/{n} total train)")
    else:
        train_cam_infos = all_train_cam_infos

    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    # Normalization uses ALL training cameras for consistency across timesteps
    nerf_normalization = getNerfppNorm(all_train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender" : readNerfSyntheticInfo,
}
