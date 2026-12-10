from abc import ABCMeta, abstractmethod
from collections import OrderedDict

import torch
import torch.distributed as dist
from mmengine.model import BaseModel


class BaseArchitecture(BaseModel, metaclass=ABCMeta):
    """Base class for mmhuman3d architecture.

    A batch is the dict of :func:`human_collate`; the data preprocessor only
    moves it to the device of the model.
    """

    def __init__(self, init_cfg=None):
        super(BaseArchitecture, self).__init__(init_cfg=init_cfg)

    @abstractmethod
    def forward_train(self, **kwargs):
        pass

    @abstractmethod
    def forward_test(self, **kwargs):
        pass

    def _parse_losses(self, losses):
        """Parse the raw outputs (losses) of the network.

        Args:
            losses (dict): Raw output of the network, which usually contain
                losses and other necessary information.
        Returns:
            tuple[Tensor, dict]: (loss, log_vars), loss is the loss tensor \
                which may be a weighted sum of all losses, log_vars contains \
                all the variables to be sent to the logger.
        """
        log_vars = OrderedDict()
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                log_vars[loss_name] = loss_value.mean()
            elif isinstance(loss_value, list):
                log_vars[loss_name] = sum(_loss.mean() for _loss in loss_value)
            else:
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')

        loss = sum(_value for _key, _value in log_vars.items()
                   if 'loss' in _key)

        log_vars['loss'] = loss
        for loss_name, loss_value in log_vars.items():
            # reduce loss when distributed training
            if dist.is_available() and dist.is_initialized():
                loss_value = loss_value.data.clone()
                dist.all_reduce(loss_value.div_(dist.get_world_size()))
            log_vars[loss_name] = loss_value.item()

        return loss, log_vars

    def train_step(self, data, optim_wrapper):
        """Run one training iteration: forward, backward and optimizer step.

        Models with several optimizers (adversarial training) override this
        method.

        Args:
            data (dict): The output of dataloader.
            optim_wrapper (:obj:`mmengine.optim.OptimWrapper`): The optimizer
                wrapper of the model.

        Returns:
            dict[str, float]: The losses for the logger.
        """
        with optim_wrapper.optim_context(self):
            data = self.data_preprocessor(data, True)
            losses = self(**data, mode='loss')
            loss, log_vars = self._parse_losses(losses)
        optim_wrapper.update_params(loss)
        return log_vars

    def val_step(self, data):
        """Predict a batch.

        Returns:
            list[dict]: The predictions of the batch as a list, which
                :class:`mmengine.evaluator.Evaluator` passes to the metrics.
        """
        data = self.data_preprocessor(data, False)
        results = self(**data, mode='predict')
        return results if isinstance(results, list) else [results]

    def test_step(self, data):
        """Same as :meth:`val_step`."""
        return self.val_step(data)

    def forward(self, mode=None, **kwargs):
        """Compute the losses or the predictions.

        Args:
            mode (str, optional): ``'loss'`` or ``'predict'``. By default
                ``'loss'`` in training mode and ``'predict'`` otherwise.
        """
        if mode is None:
            mode = 'loss' if self.training else 'predict'
        if mode == 'loss':
            return self.forward_train(**kwargs)
        if mode == 'predict':
            return self.forward_test(**kwargs)
        raise ValueError(f'Invalid mode: {mode}')
