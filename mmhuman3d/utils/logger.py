import logging

from mmengine.logging import MMLogger


def get_root_logger(log_file=None, log_level=logging.INFO):
    return MMLogger.get_instance(
        'mmhuman3d', log_file=log_file, log_level=log_level)
