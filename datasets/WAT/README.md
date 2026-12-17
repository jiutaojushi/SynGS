# Download the WAT Dataset

Get the WAT (World Across Time) scenes from [CLNeRF](https://openaccess.thecvf.com/content/ICCV2023/html/Cai_CLNeRF_Continual_Learning_Meets_NeRF_ICCV_2023_paper.html) [<sup>1</sup>](#reference). Place the COLMAP-undistorted scenes under `SynGS/datasets/WAT/`. If you already have the prepared copy in the neighboring `FastGS/input/WAT/` directory, you can link to it instead.

Keep one COLMAP model for all timesteps of each scene. Image names in `sparse/0/images.bin` should include the `IMG_*` subdirectory relative to `images/`.

```text
SynGS/
└── datasets/
    └── WAT/
        ├── kitchen_undistorted/
        │   ├── images/
        │   │   ├── IMG_6249/
        │   │   │   └── IMG_6249_0.png
        │   │   ├── IMG_6250/
        │   │   │   └── IMG_6250_0.png
        │   │   └── ...
        │   └── sparse/
        │       └── 0/
        │           ├── cameras.bin
        │           ├── images.bin
        │           └── points3D.bin
        └── ...
```

## Undistort the scenes

Install COLMAP and use the original distorted images with their existing joint COLMAP reconstruction. The script does not estimate poses or run feature matching. All timesteps of a scene must share one model, whose image names retain their `IMG_*` subdirectories.

For a raw scene at `/path/to/WAT_raw/kitchen/`, the default input layout is:

```text
kitchen/
├── images/
│   ├── IMG_6249/
│   ├── IMG_6250/
│   └── ...
└── sparse/
    └── 0/
        ├── cameras.bin
        ├── images.bin
        └── points3D.bin
```

From the `SynGS/` root, validate the input and preview the COLMAP command, then process the scene:

```bash
python scripts/undistort_wat.py /path/to/WAT_raw/kitchen --dry-run
python scripts/undistort_wat.py /path/to/WAT_raw/kitchen
```

This writes `datasets/WAT/kitchen_undistorted/images/` and `datasets/WAT/kitchen_undistorted/sparse/0/`. Both the images and camera intrinsics are updated by `colmap image_undistorter`; renaming a raw scene to `_undistorted` is not sufficient.

Pass multiple scene paths to process a batch. Use `--output-root` for a different destination:

```bash
python scripts/undistort_wat.py /path/to/WAT_raw/kitchen /path/to/WAT_raw/breville --output-root datasets/WAT
```

The script detects models under `sparse/0`, `sparse`, `colmap/sparse/0`, `colmap/sparse`, or `distorted/sparse/0`, and accepts either COLMAP binary or text models. Use `--model` to select a different model directory, or `--images` for an image directory other than `images`. These paths are relative to each input scene unless absolute. `--scene-name` overrides the output name for a single scene; for example, use `--scene-name car_resized` or `--scene-name grill_resized` when the raw directory has a different name but its prepared images already correspond to those scenes.

By default `--max-image-size -1` leaves COLMAP's output dimensions uncapped; undistortion may still change the width and height through cropping and the updated intrinsics. For baseline comparisons, use the same prepared images and intrinsics as FastGS, then train and evaluate with `-r 1`. A positive `--max-image-size` adds a size limit and changes that protocol.

Every registered input image must exist, and each `IMG_*` timestep folder must have registered views. COLMAP exports only registered images. The script checks that all of them were written, keeps their relative names, and creates the final scene only after validation. Existing output directories are rejected. The source scene is left intact; COLMAP's unused stereo workspace and helper shell scripts are not kept in the final output.

## Scenes

The prepared copy has 11 scenes and 61 timesteps. SynGS sorts the `IMG_*` folders by name and uses one timestep per folder.

| `SCENES` value | Directory | Timesteps |
| --- | --- | ---: |
| `breville` | `breville_undistorted` | 5 |
| `car_resized` | `car_resized_undistorted` | 5 |
| `community` | `community_undistorted` | 10 |
| `dyson` | `dyson_undistorted` | 5 |
| `grill_resized` | `grill_resized_undistorted` | 5 |
| `kitchen` | `kitchen_undistorted` | 5 |
| `living_room` | `living_room_undistorted` | 5 |
| `mac` | `mac_undistorted` | 6 |
| `ninja` | `ninja_undistorted` | 5 |
| `spa` | `spa_undistorted` | 5 |
| `street` | `street_undistorted` | 5 |

## Run SynGS

From the `SynGS/` root, preview one scene or run all scenes:

```bash
SCENES=kitchen bash scripts/run_wat.sh --dry-run
bash scripts/run_wat.sh
```

The launcher uses `-r 1` (the prepared images' full resolution). Replay metrics use held-out views: the first registered camera and every eighth camera after it, in filename order within each timestep.

## Reference

1. Zhipeng Cai and Matthias Müller. *CLNeRF: Continual Learning Meets NeRF*. ICCV, 2023.
