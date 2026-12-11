from collections.abc import Sequence

from mmhuman3d.registry import build_in_scope
from ..builder import PIPELINES


@PIPELINES.register_module()
class Compose(object):
    """Compose a data pipeline with a sequence of transforms.

    Args:
        transforms (list[dict | callable]):
            Either config dicts of transforms or transform objects.
    """

    def __init__(self, transforms):
        assert isinstance(transforms, Sequence)
        self.transforms = []
        for transform in transforms:
            if isinstance(transform, dict):
                transform = build_in_scope(PIPELINES, transform)
                self.transforms.append(transform)
            elif callable(transform):
                self.transforms.append(transform)
            else:
                raise TypeError('transform must be callable or a dict, but got'
                                f' {type(transform)}')
        self._drop_unused_full_image()

    def _drop_unused_full_image(self):
        """Tell ``MeshAffine`` not to keep the full image when nothing in the
        pipeline uses it.

        ``MeshAffine`` crops the person and keeps a copy of the full image as
        ``ori_img``, which the later transforms then also process. Only models
        such as ExPose collect it; for a photo this takes most of the loading
        time. Pipelines with transforms defined elsewhere, or without
        ``Collect`` at the end, are left as they are.
        """
        package = __name__.rsplit('.', 1)[0] + '.'
        if not self.transforms or any(
                not type(t).__module__.startswith(package)
                for t in self.transforms):
            return
        collect = self.transforms[-1]
        if type(collect).__name__ != 'Collect':
            return
        used = [*collect.keys, *collect.meta_keys]
        for t in self.transforms[:-1]:
            used.extend(getattr(t, 'keys', None) or [])
        if 'ori_img' not in used:
            for t in self.transforms:
                if hasattr(t, 'keep_ori_img'):
                    t.keep_ori_img = False

    def __call__(self, data):
        for t in self.transforms:
            data = t(data)
            if data is None:
                return None
        return data

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += f'\n    {t}'
        format_string += '\n)'
        return format_string
