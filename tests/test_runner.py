import numpy as np
import pytest
import torch
import torch.nn as nn
from mmengine.evaluator import Evaluator
from mmengine.runner import Runner

from mmhuman3d.core.optimizer import (
    SubmoduleOptimWrapperConstructor,
    build_optimizers,
)
from mmhuman3d.data.datasets import human_collate
from mmhuman3d.models.architectures.base_architecture import BaseArchitecture
from mmhuman3d.models.body_models.utils import forward_in_chunks
from mmhuman3d.utils import register_all_modules


class ToyModel(BaseArchitecture):

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 3)

    def forward_train(self, x, y, **kwargs):
        return dict(reg_loss=((self.head(x) - y)**2).mean())

    def forward_test(self, x, sample_idx, **kwargs):
        return dict(
            keypoints_3d=self.head(x), vertices=x, image_idx=sample_idx)


class ToyDataset(torch.utils.data.Dataset):
    EVAL_KEYS = ('keypoints_3d', 'image_idx')

    def __len__(self):
        return 10

    def __getitem__(self, idx):
        x = torch.full((3, ), float(idx))
        return dict(
            x=x,
            y=2 * x,
            sample_idx=torch.LongTensor([idx]),
            img_metas=dict(image_path=f'{idx}.jpg'))

    def evaluate(self, outputs, res_folder, metric, scale=1.):
        assert metric == ['mpjpe']
        assert all(set(o) == set(self.EVAL_KEYS) for o in outputs)
        index = [int(o['image_idx'][0]) for o in outputs]
        assert index == list(range(10))
        pred = np.concatenate([o['keypoints_3d'] for o in outputs])
        target = 2. * np.arange(10)[:, None]
        return dict(MPJPE=scale * np.abs(pred - target).mean())


def _loader(shuffle):
    return dict(
        batch_size=4,
        num_workers=0,
        sampler=dict(type='DefaultSampler', shuffle=shuffle),
        collate_fn=human_collate,
        dataset=ToyDataset())


def test_runner(tmp_path):
    """Train, validate and test with the loops, the metric and the collate
    function of MMHuman3D."""
    register_all_modules()
    evaluator = dict(type='HumanMeshMetric', metric='mpjpe', scale=10.)
    runner = Runner(
        model=ToyModel(),
        work_dir=str(tmp_path),
        train_dataloader=_loader(True),
        val_dataloader=_loader(False),
        test_dataloader=_loader(False),
        optim_wrapper=dict(optimizer=dict(type='Adam', lr=0.05)),
        train_cfg=dict(by_epoch=True, max_epochs=3),
        val_cfg=dict(type='HumanMeshValLoop'),
        test_cfg=dict(type='HumanMeshTestLoop'),
        val_evaluator=evaluator,
        test_evaluator=evaluator,
        default_scope='mmhuman3d',
        experiment_name='toy')
    before = runner.test()['MPJPE']
    runner.train()
    assert runner.test()['MPJPE'] < before


def test_metric_needs_dataset():
    register_all_modules()
    evaluator = Evaluator(dict(type='HumanMeshMetric'))
    with pytest.raises(RuntimeError, match='HumanMeshValLoop'):
        evaluator.process([dict(image_idx=torch.zeros(1))], None)


def test_human_collate():
    batch = human_collate([ToyDataset()[i] for i in range(3)])
    assert batch['x'].shape == (3, 3)
    assert batch['img_metas'] == [
        dict(image_path=f'{i}.jpg') for i in range(3)
    ]


def test_submodule_optimizers():
    model = nn.Module()
    model.backbone = nn.Linear(2, 2)
    model.disc = nn.Linear(2, 1)
    cfgs = dict(
        backbone=dict(type='Adam', lr=0.1), disc=dict(type='SGD', lr=0.2))
    wrappers = SubmoduleOptimWrapperConstructor(
        {k: dict(optimizer=v)
         for k, v in cfgs.items()})(
             model)
    assert set(wrappers.keys()) == {'backbone', 'disc'}
    assert wrappers['disc'].get_lr()['lr'] == [0.2]
    optimizers = build_optimizers(model, cfgs)
    assert isinstance(optimizers['backbone'], torch.optim.Adam)


def test_forward_in_chunks():

    def body_model(betas, body_pose, pose2rot):
        assert len(betas) == len(body_pose) <= 4 and pose2rot is False
        return dict(vertices=betas * 2, joints=body_pose + 1)

    betas, pose = torch.rand(10, 3), torch.rand(10, 5)
    out = forward_in_chunks(
        body_model, chunk_size=4, betas=betas, body_pose=pose, pose2rot=False)
    assert torch.equal(out['vertices'], betas * 2)
    assert torch.equal(out['joints'], pose + 1)
