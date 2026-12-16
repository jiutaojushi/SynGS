# SynGS: Synergistic Continual Learning and Change Detection with Gaussian Splatting

**Rui Huang**<sup>1</sup>, **Haojie Tao**<sup>1</sup>, **Sen Gao**<sup>1</sup>, **Qing Guo**<sup>2,*</sup>

<sup>1</sup> Civil Aviation University of China, Tianjin, China  
<sup>2</sup> Nankai University, Tianjin, China  
<sup>*</sup> Corresponding author

**NeurIPS 2026**

[Installation](#installation) · [Datasets](#datasets) · [Usage](#usage) · [Acknowledgments](#acknowledgments) · [Citation](#citation)

![SynGS teaser: continual 3D scene updating, change detection, and replay](assets/syngs-teaser.png)

*Figure 1 from the paper. SynGS updates changing regions while preserving static structures and recovering earlier scene states.*

## Overview

SynGS jointly learns per-Gaussian change probabilities and updates a 3D Gaussian scene as new observations arrive. It uses these probabilities to guide reconstruction, account for lighting differences, and render multi-view change masks. The saved scene history lets SynGS render previously observed timesteps after subsequent updates.

![SynGS method overview: multi-view change cues, Gaussian updates, mask refinement, and history replay](assets/syngs-overview.png)

*Figure 2 from the paper. SynGS combines change cues from multiple views in 3D, updates the scene, and refines the change masks.*

## Installation

Training and rendering require Linux, an NVIDIA GPU with a working driver, and a CUDA 11.8 Toolkit with `nvcc` and a compatible C++ compiler. The environment pins Python 3.10, PyTorch 2.5.0, and torchvision 0.20.0. Run the following from the repository root:

```bash
conda env create -f environment.yml
conda activate syngs
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install --no-build-isolation -r requirements-cuda.txt
```

Set `CUDA_HOME` to the location of your CUDA 11.8 Toolkit. Install the three CUDA extensions after PyTorch so that they build against the active environment. See [environment.yml](environment.yml) and [requirements-cuda.txt](requirements-cuda.txt). If Conda reports a `libmamba` compatibility error, retry the environment creation command with `--solver classic`.

### Model weights

The default change detection cue uses [DINOv2](https://github.com/facebookresearch/dinov2) with the [ViT-L/14 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth). Keep the repository and checkpoint locally and set the following paths if they are not already in the Torch Hub cache:

```bash
export SYNGS_DINOV2_REPO=/path/to/dinov2
export SYNGS_DINOV2_WEIGHTS=/path/to/dinov2_vitl14_pretrain.pth
```

LPIPS evaluation uses VGG16 and LPIPS weights from the Torch Hub cache, or downloads them on first use. Pass `--skip_lpips` to omit this metric.

## Datasets

Download and prepare the scenes according to the linked dataset instructions. The launchers expect the following directories relative to the repository root:

| Dataset source | Preparation | Available scenes | Scene directory | Default resolution |
| --- | --- | --- | --- | --- |
| [WAT / CLNeRF](https://openaccess.thecvf.com/content/ICCV2023/html/Cai_CLNeRF_Continual_Learning_Meets_NeRF_ICCV_2023_paper.html) | [README](datasets/WAT/README.md) | 11 scenes, 61 timesteps in total | `datasets/WAT/<scene>_undistorted/` | `-r 1` |
| [PASLCD / MV3DCD](https://github.com/Chumsy0725/MV3DCD) | [README](datasets/PASLCD/README.md) | 10 scenes, 2 instances per scene | `datasets/PASLCD/<scene>/<instance>/` | `-r 4` |
| [CL-Splats Real-World](https://cl-splats.github.io/) | [README](datasets/clsplat-realworld/README.md) | 5 scenes, 2 timesteps per scene | `datasets/clsplat-realworld/<scene>/` | `-r 1` |

`-r 1` uses the prepared image resolution; `-r 4` divides both image dimensions by four. For raw WAT scenes, install [COLMAP](https://colmap.github.io/) and use the original images with their joint sparse reconstruction. For example:

```bash
python scripts/undistort_wat.py /path/to/WAT_raw/kitchen
```

This creates `datasets/WAT/kitchen_undistorted/` with the undistorted images and updated COLMAP intrinsics. See the [WAT preparation instructions](datasets/WAT/README.md#undistort-the-scenes) for the input layout and batch processing.

## Usage

Run the command for your dataset from the repository root after preparing its scenes. Each command trains through every timestep and evaluates the saved scene history.

### WAT

Trains all 11 scenes and evaluates held-out views. Runs are saved under `output/wat/`. [Launcher](scripts/run_wat.sh)

```bash
bash scripts/run_wat.sh
```

### PASLCD

Trains both instances of all 10 scenes. For each instance, the launcher trains T0, resumes from the T0 checkpoint for T1, and evaluates replay and change masks. Runs are saved under `output/paslcd/`. [Launcher](scripts/run_paslcd.sh)

```bash
INSTANCES="Instance_1 Instance_2" bash scripts/run_paslcd.sh
```

### CL-Splats Real-World

Trains all five scenes and evaluates replay on the training views of each timestep. Runs are saved under `output/clsplat-realworld/`. [Launcher](scripts/run_clsplat.sh)

```bash
bash scripts/run_clsplat.sh
```

Each run writes RGB metrics to `render_metrics_summary.json`. PASLCD also writes `change_detection_metrics.json`.

### Common options

Set `SCENES`, `INSTANCES`, and `VOTE_RATIO` before `bash`. Pass command-line flags after the script name.

| Option | Supported launchers | Effect |
| --- | --- | --- |
| `SCENES="kitchen breville"` | All | Runs a space-separated subset. Use the scene names listed in the corresponding dataset README. |
| `INSTANCES="Instance_1 Instance_2"` | PASLCD | Selects which instances to run. Defaults to `Instance_1`. |
| `-r N` | All | Uses full resolution at `1` or divides both dimensions by `2`, `4`, or `8`. Defaults to `1` for WAT and CL-Splats and `4` for PASLCD. |
| `--num_timesteps N` | WAT, CL-Splats | Runs the first `N` timesteps. Defaults to all available timesteps. |
| `--t0_iters N`, `--step_iters N` | WAT, CL-Splats | Set the iteration budget for T0 and each later timestep. Both default to `15000`. |
| `--cd_cue MODE` | All | Selects the initial change detection cue. Use `intersection` (default), `ssim`, or `dino`. |
| `--mask_refine_steps N` | All | Sets the number of mask refinement steps. Defaults to `1000`. |
| `VOTE_RATIO=0.3` | PASLCD | Sets the multi-view vote ratio. Defaults to `0.3`. |
| `--skip_lpips` | All | Skips LPIPS evaluation and its model weights. |
| `--dry-run` | All | Prints the training and evaluation commands for the selected scenes. |

```bash
SCENES=kitchen bash scripts/run_wat.sh --num_timesteps 2 --dry-run
```

## License

See [LICENSE.md](LICENSE.md) for the terms covering non-commercial research and evaluation.

## Acknowledgments

We thank the authors and maintainers of [3D Gaussian Splatting (3DGS)](https://github.com/graphdeco-inria/gaussian-splatting) and [FastGS](https://github.com/fastgs/FastGS) for releasing their implementations. SynGS builds on the 3DGS representation and uses the FastGS rasterizer and its multi-view densification and pruning scores.

## Citation

If you use SynGS in your research, please cite:

```bibtex
@inproceedings{huang2026syngs,
  title     = {{SynGS}: Synergistic Continual Learning and Change Detection with Gaussian Splatting},
  author    = {Huang, Rui and Tao, Haojie and Gao, Sen and Guo, Qing},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
