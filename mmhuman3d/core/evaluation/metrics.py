# Copyright (c) OpenMMLab. All rights reserved.
import tempfile
from typing import Optional, Sequence, Union

import numpy as np
import torch
from mmengine.evaluator import BaseMetric

from mmhuman3d.registry import METRICS


@METRICS.register_module()
class HumanMeshMetric(BaseMetric):
    """Evaluate 3D human pose and shape with the ``evaluate`` method of the
    dataset, which holds the ground truth.

    The dataset is set by :class:`HumanMeshValLoop` and
    :class:`HumanMeshTestLoop`.

    Args:
        metric (str | list[str]): Metrics to compute, e.g. ``'pa-mpjpe'`` or
            ``['mpjpe', 'pa-mpjpe']``; see ``ALLOWED_METRICS`` of the dataset.
        res_folder (str, optional): Folder for the predictions
            (``result_keypoints.json``). By default they are not kept.
        collect_device (str): See :class:`mmengine.evaluator.BaseMetric`.
        prefix (str, optional): See :class:`mmengine.evaluator.BaseMetric`.
        kwargs (dict): Other arguments of the ``evaluate`` method.
    """

    def __init__(self,
                 metric: Union[str, Sequence[str]] = 'pa-mpjpe',
                 res_folder: Optional[str] = None,
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None,
                 **kwargs) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.metric = [metric] if isinstance(metric, str) else list(metric)
        self.res_folder = res_folder
        self.eval_kwargs = kwargs
        self.dataset = None

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Keep the predictions that the dataset evaluates, one entry for each
        sample.

        Predicted vertices are large (6890 x 3 values for each SMPL body) and
        only kept for the datasets that need them.
        """
        if self.dataset is None:
            raise RuntimeError('HumanMeshMetric needs the dataset: use '
                               "`val_cfg = dict(type='HumanMeshValLoop')` and "
                               "`test_cfg = dict(type='HumanMeshTestLoop')`.")
        for pred in data_samples:
            pred = {
                k: v.detach().cpu().numpy() if torch.is_tensor(v) else v
                for k, v in pred.items() if k in self.dataset.EVAL_KEYS
            }
            index = np.asarray(pred['image_idx']).reshape(-1)
            for i in range(len(index)):
                self.results.append({
                    k: v[i:i + 1]
                    for k, v in dict(pred, image_idx=index).items()
                })

    def compute_metrics(self, results: list) -> dict:
        """Evaluate the predictions of the whole dataset."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            return dict(
                self.dataset.evaluate(
                    results,
                    self.res_folder or tmp_dir,
                    metric=self.metric,
                    **self.eval_kwargs))
