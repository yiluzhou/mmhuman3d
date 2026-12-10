# Copyright (c) OpenMMLab. All rights reserved.
"""Registries that MMEngine's Runner builds from, as children of MMEngine's
root registries (scope ``mmhuman3d``).

The components of the models (backbones, necks, heads, losses, body models,
...) keep their own registries in the ``builder.py`` files of
``mmhuman3d.models``, because names such as ``L1Loss`` are used by several
packages.
"""
from mmengine.registry import DATASETS as MMENGINE_DATASETS
from mmengine.registry import FUNCTIONS as MMENGINE_FUNCTIONS
from mmengine.registry import LOOPS as MMENGINE_LOOPS
from mmengine.registry import METRICS as MMENGINE_METRICS
from mmengine.registry import MODELS as MMENGINE_MODELS
from mmengine.registry import \
    OPTIM_WRAPPER_CONSTRUCTORS as MMENGINE_OPTIM_WRAPPER_CONSTRUCTORS
from mmengine.registry import TRANSFORMS as MMENGINE_TRANSFORMS
from mmengine.registry import Registry

MODELS = Registry(
    'model',
    parent=MMENGINE_MODELS,
    scope='mmhuman3d',
    locations=['mmhuman3d.models.architectures.builder'])
DATASETS = Registry(
    'dataset',
    parent=MMENGINE_DATASETS,
    scope='mmhuman3d',
    locations=['mmhuman3d.data.datasets'])
TRANSFORMS = Registry(
    'transform',
    parent=MMENGINE_TRANSFORMS,
    scope='mmhuman3d',
    locations=['mmhuman3d.data.datasets.pipelines'])
FUNCTIONS = Registry(
    'function',
    parent=MMENGINE_FUNCTIONS,
    scope='mmhuman3d',
    locations=['mmhuman3d.data.datasets.builder'])
LOOPS = Registry(
    'loop',
    parent=MMENGINE_LOOPS,
    scope='mmhuman3d',
    locations=['mmhuman3d.engine'])
METRICS = Registry(
    'metric',
    parent=MMENGINE_METRICS,
    scope='mmhuman3d',
    locations=['mmhuman3d.core.evaluation.metrics'])
OPTIM_WRAPPER_CONSTRUCTORS = Registry(
    'optim_wrapper_constructor',
    parent=MMENGINE_OPTIM_WRAPPER_CONSTRUCTORS,
    scope='mmhuman3d',
    locations=['mmhuman3d.core.optimizer.builder'])
