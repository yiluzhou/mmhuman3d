# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.optim import OptimWrapperDict, build_optim_wrapper
from mmengine.registry import OPTIMIZERS

from mmhuman3d.registry import OPTIM_WRAPPER_CONSTRUCTORS


def build_optimizer(model, cfg):
    """Build an optimizer for all parameters of a module.

    Args:
        model (:obj:`nn.Module`): Module, or any object with a
            ``parameters()`` method.
        cfg (dict): Config dict of the optimizer, e.g.
            ``dict(type='Adam', lr=1e-3)``.

    Returns:
        :obj:`torch.optim.Optimizer`: The optimizer.
    """
    return OPTIMIZERS.build(dict(cfg, params=model.parameters()))


def build_optimizers(model, cfgs):
    """Build one optimizer, or one for each of several submodules.

    Args:
        model (:obj:`nn.Module`): The model with parameters to be optimized.
        cfgs (dict): The config dict of the optimizer, or a dict of config
            dicts, one for each submodule of the model:
            ``dict(backbone=dict(type='Adam', lr=lr), head=dict(...))``.

    Returns:
        dict[:obj:`torch.optim.Optimizer`] | :obj:`torch.optim.Optimizer`:
            The initialized optimizers.
    """
    if hasattr(model, 'module'):
        model = model.module
    if all(isinstance(v, dict) for v in cfgs.values()):
        return {
            key: build_optimizer(getattr(model, key), cfg)
            for key, cfg in cfgs.items()
        }
    return build_optimizer(model, cfgs)


@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
class SubmoduleOptimWrapperConstructor:
    """Build one optimizer wrapper for each configured submodule of a model.

    Used by the models that update their parts separately, such as the mesh
    estimators with a discriminator:

    .. code-block:: python

        optim_wrapper = dict(
            constructor='SubmoduleOptimWrapperConstructor',
            backbone=dict(optimizer=dict(type='Adam', lr=2.5e-4)),
            head=dict(optimizer=dict(type='Adam', lr=2.5e-4)),
            disc=dict(optimizer=dict(type='Adam', lr=1e-4)))

    Args:
        optim_wrapper_cfg (dict): Config dicts of the optimizer wrappers, with
            the names of the submodules as keys.
        paramwise_cfg (dict, optional): Not supported.
    """

    def __init__(self, optim_wrapper_cfg, paramwise_cfg=None):
        if paramwise_cfg is not None:
            raise ValueError('set `paramwise_cfg` in the config of each '
                             'submodule')
        self.optim_wrapper_cfg = optim_wrapper_cfg

    def __call__(self, model):
        if hasattr(model, 'module'):
            model = model.module
        return OptimWrapperDict(
            **{
                name: build_optim_wrapper(
                    getattr(model, name), dict({'type': 'OptimWrapper'}, **
                                               cfg))
                for name, cfg in self.optim_wrapper_cfg.items()
            })
