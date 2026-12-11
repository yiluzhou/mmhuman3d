import cv2
import numpy as np

from mmhuman3d.data.datasets.pipelines import Compose, RandomChannelNoise


def _pipeline(meta_keys):
    norm = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])
    return [
        dict(type='RandomChannelNoise', noise_factor=0.4),
        dict(type='GetRandomScaleRotation', rot_factor=30, scale_factor=0.25),
        dict(type='MeshAffine', img_res=224),
        dict(type='Normalize', to_rgb=True, **norm),
        dict(type='ImageToTensor', keys=['img']),
        dict(type='Collect', keys=['img'], meta_keys=meta_keys)
    ]


def _sample():
    rng = np.random.default_rng(0)
    return dict(
        img=rng.integers(0, 256, (300, 400, 3), dtype=np.uint8),
        center=np.array([200., 150.]),
        scale=np.array([180., 180.]))


def test_unused_full_image_is_dropped():
    """The crop is the same whether or not the full image is kept."""
    outputs = []
    for meta_keys in (['center'], ['center', 'ori_img']):
        np.random.seed(0)
        pipeline = Compose(_pipeline(meta_keys))
        affine = pipeline.transforms[2]
        assert affine.keep_ori_img == ('ori_img' in meta_keys)
        outputs.append(pipeline(_sample()))
    assert (outputs[0]['img'] == outputs[1]['img']).all()
    assert outputs[1]['img_metas']['ori_img'].shape == (300, 400, 3)

    # transforms of other packages may read the full image
    pipeline = _pipeline(['center'])
    pipeline.insert(3, lambda results: results)
    assert Compose(pipeline).transforms[2].keep_ori_img


def test_channel_noise_lookup():
    rng = np.random.default_rng(0)
    for i in range(50):
        img = rng.integers(0, 256, (37, 41, 3), dtype=np.uint8)
        factors = rng.uniform(0.6, 1.4, (1, 3))
        if i % 5 == 0:
            factors = np.round(factors * 2) / 2  # rounding of exact halves
        expected = cv2.multiply(img, factors)
        np.testing.assert_array_equal(
            RandomChannelNoise._scale(img, factors), expected)
