# Download the CL-Splats Real-World Dataset

Get the real-world scenes from the [CL-Splats project](https://cl-splats.github.io/) [<sup>1</sup>](#reference). Place the COLMAP-prepared scenes under `SynGS/datasets/clsplat-realworld/`. If you already have the prepared copy in the neighboring `FastGS/input/clsplat-realworld/` directory, you can link to it instead.

Keep the undistorted images for both timesteps in the same `images/` directory, with a shared COLMAP model in `sparse/0/`. The registered image names in the COLMAP model must match the files in `images/`.

```text
SynGS/
└── datasets/
    └── clsplat-realworld/
        ├── cone/
        │   ├── images/
        │   │   ├── day_0_0001.png
        │   │   ├── day_1_0001.png
        │   │   └── ...
        │   └── sparse/
        │       └── 0/
        │           ├── cameras.bin
        │           ├── images.bin
        │           └── points3D.bin
        ├── cupboard/
        ├── desk/
        ├── room/
        └── shelf/
```

## Scenes

There are five scenes: `cone`, `cupboard`, `desk`, `room`, and `shelf`. Each scene has a reference timestep (T0, `day_0_*`) and a changed timestep (T1, `day_1_*`).

## Run SynGS

From the `SynGS/` root, preview selected scenes or run all five:

```bash
SCENES="cone desk" bash scripts/run_clsplat.sh --dry-run
bash scripts/run_clsplat.sh
```

The launcher uses `-r 1` (the prepared images' full resolution). It evaluates each timestep on its own training views and writes `render_metrics_summary.json` under `output/clsplat-realworld/<scene>_<timestamp>/`.

## Reference

1. J. Ackermann, J. Kulhanek, S. Cai, H. Xu, M. Pollefeys, G. Wetzstein, L. Guibas, and S. Peng. *CL-Splats: Continual Learning of Gaussian Splatting with Local Optimization*. ICCV, 2025.
