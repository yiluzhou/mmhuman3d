#!/usr/bin/env bash
# Install MMHuman3D's dependencies from source: MMEngine and MMCV from the
# optimize-2026 branches, MMDetection from modernize-2026 (it has no optimize
# branch).
#
# Upstream mmengine, mmcv and mmdetection have no releases for Python 3.13+,
# NumPy 2 and PyTorch 2.10+, and PyTorch3D publishes no wheels for them.
# PyTorch and torchvision must already be installed. mmcv and PyTorch3D
# compile their CUDA code when FORCE_CUDA=1 is set (then CUDA_HOME must point
# to a CUDA toolkit matching PyTorch's CUDA version). Used by CI;
# see docs/install.md.
#
#   FORK=https://github.com/<user> BRANCH=optimize-2026 bash install_deps.sh
set -euxo pipefail
FORK=${FORK:-https://github.com/yiluzhou}
BRANCH=${BRANCH:-optimize-2026}
MODERNIZE_BRANCH=${MODERNIZE_BRANCH:-modernize-2026}
# tested commit of PyTorch3D (0.7.9)
PYTORCH3D=${PYTORCH3D:-590f1630a5c83e053d7f34af2b2c0b4cb3794282}

python -m pip install -U pip setuptools wheel ninja numpy \
    opencv-python-headless
python -m pip install "mmengine @ git+${FORK}/mmengine.git@${BRANCH}"
python -m pip install --no-build-isolation -v \
    "mmcv @ git+${FORK}/mmcv.git@${BRANCH}"
python -m pip install --no-build-isolation \
    "mmdet @ git+${FORK}/mmdetection.git@${MODERNIZE_BRANCH}"

# PyTorch's headers need C++20 since 2.15, PyTorch3D still asks for C++17
P3D_DIR=$(mktemp -d)
git -C "${P3D_DIR}" init -q
git -C "${P3D_DIR}" fetch -q --depth 1 \
    https://github.com/facebookresearch/pytorch3d.git "${PYTORCH3D}"
git -C "${P3D_DIR}" checkout -q FETCH_HEAD
sed -i 's/-std=c++17/-std=c++20/' "${P3D_DIR}/setup.py"
python -m pip install iopath
python -m pip install --no-build-isolation --no-deps "${P3D_DIR}"
rm -rf "${P3D_DIR}"

python -m pip install -r requirements/runtime.txt
