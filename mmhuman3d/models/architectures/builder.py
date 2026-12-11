# Copyright (c) OpenMMLab. All rights reserved.

from mmhuman3d.registry import MODELS as ARCHITECTURES
from mmhuman3d.registry import build_in_scope
from .cliff_mesh_estimator import CliffImageBodyModelEstimator
from .expressive_mesh_estimator import SMPLXImageBodyModelEstimator
from .hybrik import HybrIK_trainer
from .mesh_estimator import ImageBodyModelEstimator, VideoBodyModelEstimator
from .pymafx import PyMAFX

ARCHITECTURES.register_module(name='HybrIK_trainer', module=HybrIK_trainer)
ARCHITECTURES.register_module(
    name='ImageBodyModelEstimator', module=ImageBodyModelEstimator)
ARCHITECTURES.register_module(
    name='VideoBodyModelEstimator', module=VideoBodyModelEstimator)
ARCHITECTURES.register_module(
    name='SMPLXImageBodyModelEstimator', module=SMPLXImageBodyModelEstimator)
ARCHITECTURES.register_module(
    name='CliffImageBodyModelEstimator', module=CliffImageBodyModelEstimator)
ARCHITECTURES.register_module(name='PyMAFX', module=PyMAFX)


def build_architecture(cfg):
    """Build framework."""
    if cfg is None:
        return None
    return build_in_scope(ARCHITECTURES, cfg)
