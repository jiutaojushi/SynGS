# Download the PASLCD Dataset

Get the PASLCD images and change masks from the [MV3DCD project](https://github.com/Chumsy0725/MV3DCD) [<sup>1</sup>](#reference). Place the COLMAP-prepared scenes under `SynGS/datasets/PASLCD/`. If you already have the prepared copy in the neighboring `FastGS/input/PASLCD/` directory, you can link to it instead.

Keep each instance in its own directory with its images, ground-truth masks, and COLMAP model. For example:

```text
SynGS/
└── datasets/
    └── PASLCD/
        ├── Cantina/
        │   ├── Instance_1/
        │   │   ├── images/
        │   │   │   ├── Inst_1_IMG_3026.jpg
        │   │   │   ├── Inst_1_test_IMG_2863.jpg
        │   │   │   └── ...
        │   │   ├── gt_mask/
        │   │   │   ├── Inst_1_test_IMG_2863.png
        │   │   │   └── ...
        │   │   └── sparse/
        │   │       └── 0/
        │   │           ├── cameras.bin
        │   │           ├── images.bin
        │   │           └── points3D.bin
        │   └── Instance_2/
        └── ...
```

## Scenes

The prepared copy contains `Cantina`, `Garden`, `Lounge`, `Lunch_room`, `Meeting_room`, `Playground`, `Porch`, `Pots`, `Printing_area`, and `Zen`. Each scene has `Instance_1` and `Instance_2`, for 20 instances in total.

Each instance has two timesteps. Images without `_test_` in the name belong to T0; images with `_test_` belong to T1. Here `_test_` identifies the changed scene, not a held-out camera split. Ground-truth masks in `gt_mask/` use the same filename stem as their corresponding T1 images.

## Run SynGS

From the `SynGS/` root:

```bash
SCENES=Garden INSTANCES=Instance_1 bash scripts/run_paslcd.sh --dry-run
INSTANCES="Instance_1 Instance_2" bash scripts/run_paslcd.sh
```

Without `INSTANCES`, the launcher runs `Instance_1` for each selected scene. It uses `-r 4` (one quarter of the input width and height), evaluates RGB replay on the training views for each timestep, and scores the predicted T1 masks against `gt_mask/`. The scores are written to `render_metrics_summary.json` and `change_detection_metrics.json` in the run directory.

## Reference

1. C. J. Galappaththige, J. Lai, L. Windrim, D. Dansereau, N. Sünderhauf, and D. Miller. *Multi-View Pose-Agnostic Change Localization with Zero Labels*. CVPR, 2025, pp. 11600–11610.
