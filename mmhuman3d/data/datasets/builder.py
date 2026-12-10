import platform
from typing import Optional, Union

from mmengine.registry import build_from_cfg
from torch.utils.data import default_collate
from torch.utils.data.dataset import Dataset

from mmhuman3d.registry import DATASETS, FUNCTIONS
from mmhuman3d.registry import TRANSFORMS as PIPELINES

if platform.system() != 'Windows':
    # https://github.com/pytorch/pytorch/issues/973
    import resource
    rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    base_soft_limit = rlimit[0]
    hard_limit = rlimit[1]
    soft_limit = min(max(4096, base_soft_limit), hard_limit)
    resource.setrlimit(resource.RLIMIT_NOFILE, (soft_limit, hard_limit))

__all__ = [
    'DATASETS', 'PIPELINES', 'build_dataset', 'human_collate'
]


@FUNCTIONS.register_module()
def human_collate(batch: list):
    """Collate the dicts of the datasets into a batch.

    Every field is stacked into a tensor, except those whose name ends with
    ``img_metas``, which become a list with one entry for each sample.

    Args:
        batch (list[dict]): Samples of a dataset.
    """
    if not isinstance(batch[0], dict):
        return default_collate(batch)
    return {
        key: [sample[key] for sample in batch]
        if key.endswith('img_metas') else default_collate(
            [sample[key] for sample in batch])
        for key in batch[0]
    }


def build_dataset(cfg: Union[dict, list, tuple],
                  default_args: Optional[Union[dict, None]] = None):
    """"Build dataset by the given config."""
    from .dataset_wrappers import (
        ConcatDataset,
        RepeatDataset,
    )
    if isinstance(cfg, (list, tuple)):
        dataset = ConcatDataset([build_dataset(c, default_args) for c in cfg])
    elif cfg['type'] == 'RepeatDataset':
        dataset = RepeatDataset(
            build_dataset(cfg['dataset'], default_args), cfg['times'])
    else:
        dataset = build_from_cfg(cfg, DATASETS, default_args)

    return dataset
