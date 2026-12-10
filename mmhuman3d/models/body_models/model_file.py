# Copyright (c) OpenMMLab. All rights reserved.
"""Read the official SMPL model files without chumpy.

The files are Python 2 pickles in which some arrays are ``chumpy.ch.Ch``
objects. Chumpy does not support current versions of Python and NumPy, and only
the values of these arrays are needed.
"""
import os.path as osp
import pickle

import numpy as np
import scipy.sparse
from smplx.utils import Struct


class _ChumpyArray:
    """Stand-in for ``chumpy.ch.Ch`` that keeps the value of the array."""

    def __setstate__(self, state):
        if 'x' not in state:
            raise ValueError('The model file has a chumpy object without a '
                             'value; convert the file with chumpy first.')
        self.x = np.asarray(state['x'])


class _ModelUnpickler(pickle.Unpickler):

    def find_class(self, module, name):
        if module == 'chumpy.ch' and name == 'Ch':
            return _ChumpyArray
        if module == 'scipy.sparse.csc':  # private module since SciPy 1.8
            return getattr(scipy.sparse, name)
        return super().find_class(module, name)


def load_model_file(path):
    """Load an SMPL model file (``.pkl``).

    Args:
        path (str): Path of the file.

    Returns:
        dict: Content of the file, with NumPy arrays in place of chumpy
            arrays.
    """
    with open(path, 'rb') as f:
        data = _ModelUnpickler(f, encoding='latin1').load()
    return {
        k: v.x if isinstance(v, _ChumpyArray) else v
        for k, v in data.items()
    }


def load_smpl_struct(model_path, gender='neutral'):
    """Load the ``data_struct`` of :class:`smplx.SMPL`.

    Args:
        model_path (str): Path of the model file, or of the folder with
            ``SMPL_{GENDER}.pkl``.
        gender (str): Gender of the model. Default: 'neutral'.
    """
    if osp.isdir(model_path):
        model_path = osp.join(model_path, f'SMPL_{gender.upper()}.pkl')
    if not osp.exists(model_path):
        raise FileNotFoundError(f'Path {model_path} does not exist!')
    return Struct(**load_model_file(model_path))
