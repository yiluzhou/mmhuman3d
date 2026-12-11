#!/usr/bin/env bash
# Unit tests that need neither body models nor dataset samples, which may not
# be redistributed. With OpenMMLab's test data in data/ and tests/data/, run
# all tests with `pytest tests`.
set -euo pipefail
export PYTHONPATH=.
python -m pytest tests/test_cameras/test_cameras.py tests/test_convention.py \
    tests/test_evaluation/test_eval_utils.py tests/test_models/test_backbones \
    tests/test_models/test_losses/test_balanced_mse_loss.py \
    tests/test_models/test_losses/test_loss.py \
    tests/test_models/test_losses/test_mse_loss.py \
    tests/test_models/test_losses/test_smooth_l1_loss.py \
    tests/test_models/test_necks tests/test_runner.py \
    tests/test_transforms.py tests/test_utils/test_demo_utils.py
# every config loads, and the configs with a model build its type
python - <<'PY'
import glob

from mmengine.config import Config

from mmhuman3d.registry import MODELS
from mmhuman3d.utils import register_all_modules

register_all_modules()
for path in sorted(glob.glob('configs/**/*.py', recursive=True)):
    cfg = Config.fromfile(path)
    if 'model' in cfg and 'test_dataloader' in cfg:
        assert MODELS.get(cfg.model.type) is not None, path
PY
