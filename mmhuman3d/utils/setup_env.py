# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.registry import init_default_scope


def register_all_modules(init_scope: bool = True) -> None:
    """Import the modules of MMHuman3D so that their classes are registered.

    Args:
        init_scope (bool): Whether to make ``mmhuman3d`` the default scope of
            MMEngine's registries. Default: True.
    """
    import mmhuman3d.core.evaluation  # noqa: F401
    import mmhuman3d.core.optimizer  # noqa: F401
    import mmhuman3d.data.datasets  # noqa: F401
    import mmhuman3d.engine  # noqa: F401
    import mmhuman3d.models.architectures.builder  # noqa: F401

    if init_scope:
        init_default_scope('mmhuman3d')
