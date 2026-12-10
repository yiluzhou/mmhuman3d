# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.runner import TestLoop, ValLoop

from mmhuman3d.registry import LOOPS


def _set_dataset(loop):
    """Give the dataset to the metrics that evaluate with it."""
    for metric in loop.evaluator.metrics:
        if hasattr(metric, 'dataset'):
            metric.dataset = loop.dataloader.dataset


@LOOPS.register_module()
class HumanMeshValLoop(ValLoop):
    """Validation loop that gives its dataset to the metrics."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        _set_dataset(self)


@LOOPS.register_module()
class HumanMeshTestLoop(TestLoop):
    """Test loop that gives its dataset to the metrics."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        _set_dataset(self)
