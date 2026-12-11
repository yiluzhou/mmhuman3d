# Copyright (c) OpenMMLab. All rights reserved.
"""Registries that MMEngine's Runner builds from, as children of MMEngine's
root registries (scope ``mmhuman3d``).

The components of the models (backbones, necks, heads, losses, body models,
...) keep their own registries in the ``builder.py`` files of
``mmhuman3d.models``, because names such as ``L1Loss`` are used by several
packages.
"""
from mmengine import registry as _mmengine
from mmengine.registry import DefaultScope


def _child(name, root, location):
    return _mmengine.Registry(
        name, parent=root, scope='mmhuman3d', locations=[location])


RUNNERS = _child('runner', _mmengine.RUNNERS, 'mmhuman3d.engine')
LOOPS = _child('loop', _mmengine.LOOPS, 'mmhuman3d.engine')
HOOKS = _child('hook', _mmengine.HOOKS, 'mmhuman3d.engine')
LOG_PROCESSORS = _child('log_processor', _mmengine.LOG_PROCESSORS,
                        'mmhuman3d.engine')
DATASETS = _child('dataset', _mmengine.DATASETS, 'mmhuman3d.data.datasets')
DATA_SAMPLERS = _child('data sampler', _mmengine.DATA_SAMPLERS,
                       'mmhuman3d.data.datasets')
TRANSFORMS = _child('transform', _mmengine.TRANSFORMS,
                    'mmhuman3d.data.datasets.pipelines')
FUNCTIONS = _child('function', _mmengine.FUNCTIONS,
                   'mmhuman3d.data.datasets.builder')
MODELS = _child('model', _mmengine.MODELS,
                'mmhuman3d.models.architectures.builder')
MODEL_WRAPPERS = _child('model_wrapper', _mmengine.MODEL_WRAPPERS,
                        'mmhuman3d.models.architectures.builder')
OPTIMIZERS = _child('optimizer', _mmengine.OPTIMIZERS,
                    'mmhuman3d.core.optimizer')
OPTIM_WRAPPERS = _child('optim_wrapper', _mmengine.OPTIM_WRAPPERS,
                        'mmhuman3d.core.optimizer')
OPTIM_WRAPPER_CONSTRUCTORS = _child('optimizer wrapper constructor',
                                    _mmengine.OPTIM_WRAPPER_CONSTRUCTORS,
                                    'mmhuman3d.core.optimizer')
PARAM_SCHEDULERS = _child('parameter scheduler', _mmengine.PARAM_SCHEDULERS,
                          'mmhuman3d.core.optimizer')
EVALUATOR = _child('evaluator', _mmengine.EVALUATOR,
                   'mmhuman3d.core.evaluation')
METRICS = _child('metric', _mmengine.METRICS, 'mmhuman3d.core.evaluation')
VISUALIZERS = _child('visualizer', _mmengine.VISUALIZERS, 'mmhuman3d.engine')
VISBACKENDS = _child('vis_backend', _mmengine.VISBACKENDS, 'mmhuman3d.engine')


def build_in_scope(registry, cfg, **default_args):
    """Build an object of MMHuman3D whatever the current default scope is.

    Loading a model of another OpenMMLab package, e.g. the person detector of
    the demos, makes that package the default scope, and MMEngine would then
    look the types up there.
    """
    with DefaultScope.overwrite_default_scope('mmhuman3d'):
        return registry.build(cfg, default_args=default_args or None)


__all__ = [
    'build_in_scope',
    'RUNNERS',
    'LOOPS',
    'HOOKS',
    'LOG_PROCESSORS',
    'DATASETS',
    'DATA_SAMPLERS',
    'TRANSFORMS',
    'FUNCTIONS',
    'MODELS',
    'MODEL_WRAPPERS',
    'OPTIMIZERS',
    'OPTIM_WRAPPERS',
    'OPTIM_WRAPPER_CONSTRUCTORS',
    'PARAM_SCHEDULERS',
    'EVALUATOR',
    'METRICS',
    'VISUALIZERS',
    'VISBACKENDS',
]
