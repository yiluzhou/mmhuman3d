# Installation

<!-- TOC -->

- [Python 3.13+ and PyTorch 2.10+ (optimize-2026 branch)](#python-313-and-pytorch-210-optimize-2026-branch)
- [Original stack](#original-stack)
  - [Requirements](#requirements)
  - [Prepare environment](#prepare-environment)
  - [Install MMHuman3D](#install-mmhuman3d)
  - [A from-scratch setup script](#a-from-scratch-setup-script)

<!-- TOC -->

## Python 3.13+ and PyTorch 2.10+ (optimize-2026 branch)

On the `optimize-2026` branch MMHuman3D is ported from MMCV 1.x to MMEngine
and MMCV 2.x, as on `modernize-2026`, and it loads data and tests faster with
the same results; see [Training and test speed](#training-and-test-speed). It
runs on Python 3.13 and 3.14, PyTorch 2.10 to 2.15, CUDA 13, NumPy 2 and
OpenCV 5. The released MMEngine, MMCV and MMDetection packages do not support
this stack, so MMEngine and MMCV are built from their `optimize-2026` branches
and MMDetection from `modernize-2026`; PyTorch3D publishes no packages for it
and is built from source.

Tested combinations (Linux, RTX 3090):

| Python | PyTorch | torchvision | CUDA |
| ------ | ------- | ----------- | ---- |
| 3.13   | 2.15.0  | 0.29.2      | 13.4 |
| 3.13   | 2.10.0  | 0.25.0      | CPU  |
| 3.14   | 2.15.0  | 0.29.2      | CPU  |

Checked against MMHuman3D 0.11.0 on Python 3.8, PyTorch 1.12 and MMCV 1.7:

- Four released models give the same results on the 3DPW test set (35,515
  samples; MPJPE / PA-MPJPE in mm). The predicted joints differ by 0.02 to
  0.05 mm on average.

  | Model                  | 0.11.0          | This branch     |
  | ---------------------- | --------------- | --------------- |
  | HMR                    | 112.341 / 67.531 | 112.342 / 67.532 |
  | SPIN                   | 94.114 / 57.538  | 94.114 / 57.538  |
  | HybrIK                 | 81.086 / 49.015  | 81.087 / 49.015  |
  | PARE (trained on COCO) | 93.426 / 58.783  | 93.429 / 58.783  |

- Training steps of HMR with its discriminator, from the same weights and
  data, give the same losses (to 7 digits).
- Short HMR trainings (6 epochs on 3DPW sequences, tested on held-out
  sequences, four seeds per side) reach the same accuracy: PA-MPJPE 76.3 mm
  on this branch and 75.8 mm on 0.11, a difference smaller than the spread
  between seeds.
- Interrupted training resumes exactly (`tools/train.py ... --resume`): an HMR
  training stopped with Ctrl+C, also while it saved a checkpoint, ends with the
  same weights, optimizer state and scores as an uninterrupted one when
  dropout is off. The random state of dropout is not part of a checkpoint, so
  with dropout a resumed training is equivalent but not identical.
- The unit tests pass with OpenMMLab's test data.
- The converted training configs have the same models, datasets, optimizers,
  schedules and metrics as before.

### Before you start

- **Operating system:** Linux, or Windows through WSL2 (tested on Ubuntu
  under WSL2).
- **GPU and driver:** an NVIDIA GPU of compute capability 7.5 or newer
  (Turing, RTX 20 series, and later; CUDA 13 no longer supports older GPUs)
  and a driver for CUDA 13 (release 580 or newer). Under WSL2, install the
  driver on Windows only.
- **Tools:** `git`, a C++ compiler (`sudo apt install git build-essential` on
  Ubuntu), a CUDA 13 toolkit to compile MMCV and PyTorch3D, and `ffmpeg` for
  videos. The steps below get the last two from Conda.

`TORCH_CUDA_ARCH_LIST` sets the GPU architectures to compile for: your GPU's
compute capability, for example `7.5` (RTX 20 series, T4), `8.0` (A100),
`8.6` (RTX 30 series), `8.9` (RTX 40 series, L4), `9.0` (H100) or `12.0` (RTX
50 series). Each of `MAX_JOBS` parallel compile jobs needs up to 3 GB of
memory.

### Install

```shell
conda create --name mmhuman3d -c conda-forge python=3.13 ffmpeg -y
conda activate mmhuman3d

# a CUDA 13 toolkit, from Conda or one on the system
conda install -y cuda-toolkit=13.4
export CUDA_HOME=$CONDA_PREFIX

pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134

git clone -b optimize-2026 https://github.com/yiluzhou/mmhuman3d.git
cd mmhuman3d
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=4                    # parallel compile jobs
bash .github/workflows/scripts/install_deps.sh
pip install --no-build-isolation -e .
```

[install_deps.sh](https://github.com/yiluzhou/mmhuman3d/blob/optimize-2026/.github/workflows/scripts/install_deps.sh)
builds MMEngine, MMCV, MMDetection and PyTorch3D and installs the other
requirements; it takes 30 to 60 minutes. To use a CUDA toolkit installed on
the system instead of Conda's, set `CUDA_HOME` to it and add `$CUDA_HOME/bin`
to `PATH`. With [uv](https://docs.astral.sh/uv/), create the environment with
`uv venv --seed --python 3.13` and activate it instead of the `conda` steps,
and install `ffmpeg` (`sudo apt install ffmpeg`) and a CUDA toolkit on the
system.

Then prepare the body models as described in
[Getting Started](./getting_started.md#body-model-preparation). The official
SMPL files (`.pkl`) are read directly; the `chumpy` package is not needed.

### Docker

Only Docker and the NVIDIA driver are needed on the host; GPU access in
containers needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The [Dockerfile](https://github.com/yiluzhou/mmhuman3d/blob/optimize-2026/docker/Dockerfile)
(PyTorch 2.15.0, CUDA 13.4) builds MMHuman3D and its dependencies from their
branches on GitHub:

```shell
git clone -b optimize-2026 https://github.com/yiluzhou/mmhuman3d.git
cd mmhuman3d
docker build -t mmhuman3d --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/   # your GPU
docker run --gpus all --shm-size=8g -it \
    -v /path/to/data:/mmhuman3d/data mmhuman3d
```

`/path/to/data` holds the body models and datasets, which the image does not
contain.

### Training and test speed

What is faster on the `optimize-2026` branch, by default and with the same
results (a real HMR training loop without randomness gives bit-identical
losses, weights and validation scores on both branches; the tests below give
the same metrics to the last digit):

- **Data loading:** the image-based models no longer normalise and copy the
  full image when only the cropped person is used, and the channel noise of
  the training augmentation is applied with a lookup table. One training
  sample of HMR takes 24 ms instead of 98 ms, one test sample 9 ms instead
  of 76 ms; the samples are bit-identical.
- **Scoring:** the metrics no longer write all predictions to a temporary
  JSON file (`HumanMeshMetric(res_folder=...)` still saves them), and the
  ground-truth joints of 3DPW are computed once.
- **Memory:** `tools/train.py` and `tools/test.py` enable PyTorch's
  expandable CUDA memory segments, unless `PYTORCH_CUDA_ALLOC_CONF` is set
  (set it to `expandable_segments:False` for the previous behaviour).

On one RTX 3090 with the `tools/train.py` and `tools/test.py` defaults:

| Job                                                       | `modernize-2026` | `optimize-2026` |
| --------------------------------------------------------- | ---------------- | --------------- |
| Test HMR on 3DPW (35,515 samples, 4 workers)              | 9 min 28 s       | 3 min 3 s       |
| Test PARE (HRNet-W32) on 3DPW                             | 9 min 24 s       | 2 min 8 s       |
| Train HMR (batch 64, 6 workers), time per iteration       | 1.04 s           | 0.22 s          |

Mixed precision is opt-in, because it changes the numerics: `--amp` trains
with float16 autocast and dynamic loss scaling (`--amp-dtype bfloat16` uses
bfloat16, on Ampere or newer GPUs). It supports models with one optimizer,
such as HybrIK; HMR, SPIN, PARE and the other models that train their parts
with separate optimizers are refused. For HybrIK it saves 10 % of the GPU
memory (14.7 -> 13.3 GB at batch 64) and 6 % of the time per iteration;
short HybrIK trainings on 3DPW (8 epochs, three seeds) reach PA-MPJPE
108.8 mm with `--amp` and 112.0 mm without.

### What changed from MMHuman3D 0.11

- **Configs** use MMEngine's keys: `train_dataloader`, `val_dataloader`,
  `test_dataloader`, `optim_wrapper`, `param_scheduler`, `train_cfg`,
  `val_evaluator` and `test_evaluator` in place of `data`, `optimizer`,
  `lr_config`, `runner` and `evaluation`. Models, pipelines and datasets are
  configured as before. Checkpoints of 0.11 load unchanged.
- **Training** (`tools/train.py`): `--resume [CHECKPOINT]` replaces
  `--resume-from`, `--cfg-options` replaces `--options`, and the work
  directory is set with `--work-dir`.
- **Testing** (`tools/test.py`) computes the ground-truth bodies of the test
  set in chunks: scoring 3DPW takes 2 GB of memory instead of more than 20.
- **Demos** use MMDetection 3.x, also for tracking (`demo/tracking_cfg`), in
  place of MMTracking. Tracking (`--multi_person_demo`) also needs
  `pip install motmetrics`.
- **CUDA rasterizer:** the optional real-time renderer (`mpr_renderer`) is
  compiled by `pip install --no-build-isolation -e .` when a GPU is visible
  or `FORCE_CUDA=1` is set (as in the steps above and in the Docker image).

## Original stack

The rest of this page describes MMHuman3D 0.11 (the `main` branch).

### Requirements

- Linux
- ffmpeg
- Python 3.7+
- PyTorch 1.6.0, 1.7.0, 1.7.1, 1.8.0, 1.8.1, 1.9.0 or 1.9.1.
- CUDA 9.2+
- GCC 5+
- PyTorch3D 0.4+
- [MMCV](https://github.com/open-mmlab/mmcv) (Please install mmcv-full>=1.3.17,<1.6.0 for GPU)

Optional:
- [MMPOSE](https://github.com/open-mmlab/mmpose) (Only for demo.)
- [MMDETECTION](https://github.com/open-mmlab/mmdetection) (Only for demo.)
- [MMTRACKING](https://github.com/open-mmlab/mmtracking) (Only for multi-person demo. If you use mmtrack, please install mmcls<0.23.1, mmcv-full>=1.3.17,<1.6.0 for GPU.)

### Prepare environment

a. Create a conda virtual environment and activate it.

```shell
conda create -n open-mmlab python=3.8 -y
conda activate open-mmlab
```

b. Install ffmpeg

Install ffmpeg with conda directly and the libx264 will be built automatically.

```shell
conda install ffmpeg
```

c. Install PyTorch and torchvision following the [official instructions](https://pytorch.org/).
```shell
conda install pytorch={torch_version} torchvision cudatoolkit={cu_version} -c pytorch
```

E.g., install PyTorch 1.8.0 & CUDA 10.2.
```shell
conda install pytorch=1.8.0 torchvision cudatoolkit=10.2 -c pytorch
```

**Important:** Make sure that your compilation CUDA version and runtime CUDA version match.
Besides, for RTX 30 series GPU, cudatoolkit>=11.0 is required.

d. Install PyTorch3D from source.

For Linux:

```shell
conda install -c fvcore -c iopath -c conda-forge fvcore iopath -y
conda install -c bottler nvidiacub -y

conda install pytorch3d -c pytorch3d
```

Users may also refer to [PyTorch3D-install](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) for more details.
However, our recent tests show that installing using ``conda`` sometimes runs into dependency conflicts.
Hence, users may alternatively install Pytorch3D from source following the steps below.

```shell
git clone https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d
pip install .
cd ..
```

For Windows:

Please refer to [official installation](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) for details. Here we provide an [example](https://github.com/open-mmlab/mmhuman3d/pull/199#issue-1274739041) for user reference.
**Important:** This section is for users who want to install MMHuman3D on Windows.

Your installation is successful if you can do these in command line.

```shell
echo "import pytorch3d;print(pytorch3d.__version__); \
    from pytorch3d.renderer import MeshRenderer;print(MeshRenderer);\
    from pytorch3d.structures import Meshes;print(Meshes);\
    from pytorch3d.renderer import cameras;print(cameras);\
    from pytorch3d.transforms import Transform3d;print(Transform3d);"|python

echo "import torch;device=torch.device('cuda');\
    from pytorch3d.utils import torus;\
    Torus = torus(r=10, R=20, sides=100, rings=100, device=device);\
    print(Torus.verts_padded());"|python
```

### Install MMHuman3D

a. Build mmcv-full & mmpose & mmdet & mmtrack

- mmcv-full

We recommend you to install the pre-build package as below.

For CPU:
```shell
pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cpu/{torch_version}/index.html
```
Please replace `{torch_version}` in the url to your desired one.

For GPU:
 ```shell
 pip install "mmcv-full>=1.3.17,<=1.5.3" -f https://download.openmmlab.com/mmcv/dist/{cu_version}/{torch_version}/index.html
 ```
Please replace `{cu_version}` and `{torch_version}` in the url to your desired one.

For example, to install mmcv-full with CUDA 10.2 and PyTorch 1.8.0, use the following command:
```shell
pip install "mmcv-full>=1.3.17,<=1.5.3" -f https://download.openmmlab.com/mmcv/dist/cu102/torch1.8.0/index.html
```

See [here](https://mmcv.readthedocs.io/en/latest/get_started/installation.html) for different versions of MMCV compatible to different PyTorch and CUDA versions.
For more version download link, refer to [openmmlab-download](https://download.openmmlab.com/mmcv/dist/index.html).

Optionally you can choose to compile mmcv from source by the following command

```shell
git clone https://github.com/open-mmlab/mmcv.git -b v1.5.3
cd mmcv
MMCV_WITH_OPS=1 pip install -e .  # package mmcv-full, which contains cuda ops, will be installed after this step
# OR pip install -e .  # package mmcv, which contains no cuda ops, will be installed after this step
cd ..
```

Important: You need to run `pip uninstall mmcv` first if you have mmcv installed. If mmcv and mmcv-full are both installed, there will be `ModuleNotFoundError`.

- mmdetection (optional)

```shell
pip install "mmdet<=2.25.1"
```

Alternatively, you can also build MMDetection from source in case you want to modify the code:
```shell
git clone https://github.com/open-mmlab/mmdetection.git -b v2.25.1
cd mmdetection
pip install -r requirements/build.txt
pip install -v -e .
```

- mmpose (optional)
```shell
pip install "mmpose<=0.28.1"
```

Alternatively, you can also build MMPose from source in case you want to modify the code:

```shell
git clone https://github.com/open-mmlab/mmpose.git -b v0.28.1
cd mmpose
pip install -r requirements.txt
pip install -v -e .
```

- mmtracking (optional)

```shell
pip install "mmcls<=0.23.2" "mmtrack<=0.13.0"
```

Alternatively, you can also build MMTracking from source in case you want to modify the code:

```shell
git clone https://github.com/open-mmlab/mmtracking.git -b v0.13.0
cd mmtracking
pip install -r requirements/build.txt
pip install -v -e .  # or "python setup.py develop"
```
b. Clone the mmhuman3d repository.

```shell
git clone https://github.com/open-mmlab/mmhuman3d.git
cd mmhuman3d
```

c. Install build requirements and then install mmhuman3d.

```shell
pip install -v -e .  # or "python setup.py develop"
```

### A from-scratch setup script

```shell

# Create conda environment
conda create -n open-mmlab python=3.8 -y
conda activate open-mmlab

# Install ffmpeg
conda install ffmpeg

# Install PyTorch
conda install pytorch==1.8.0 torchvision cudatoolkit=10.2 -c pytorch -y

# Install PyTorch3D
conda install -c fvcore -c iopath -c conda-forge fvcore iopath -y
conda install -c bottler nvidiacub -y
conda install pytorch3d -c pytorch3d -y
# Alternatively from source in case of dependency conflicts
# git clone https://github.com/facebookresearch/pytorch3d.git
# cd pytorch3d
# pip install .
# cd ..

# Install mmcv-full
pip install "mmcv-full>=1.3.17,<1.6.0" -f https://download.openmmlab.com/mmcv/dist/cu102/torch1.8.0/index.html

# Optional: install mmdetection & mmpose & mmtracking
pip install "mmdet<=2.25.1"
pip install "mmpose<=0.28.1"
pip install "mmcls<=0.23.2" "mmtrack<=0.13.0"

# Install mmhuman3d
git clone https://github.com/open-mmlab/mmhuman3d.git
cd mmhuman3d
pip install -v -e .
```
