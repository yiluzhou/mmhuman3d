import mmengine
import numpy as np
import pytest
import torch
from mmengine.structures import BaseDataElement, InstanceData

from mmhuman3d.apis import (
    feature_extract,
    inference_image_based_model,
    inference_video_based_model,
    init_model,
)
from mmhuman3d.utils.demo_utils import (
    assign_track_ids,
    convert_crop_cam_to_orig_img,
    convert_verts_to_cam_coord,
    extract_feature_sequence,
    get_speed_up_interval,
    prepare_frames,
    process_mmdet_results,
    process_tracking_results,
    smooth_process,
    speed_up_process,
)


def test_inference_image_based_model():
    device_name = 'cpu'
    config = mmengine.Config.fromfile('configs/spin/resnet50_spin_pw3d.py')
    config.model.backbone.norm_cfg = dict(type='BN', requires_grad=True)
    mesh_model, _ = init_model(config, None, device=device_name)

    frames_iter = np.ones([224, 224, 3])
    person_results = [{'track_id': 0, 'bbox': [0, 0, 224, 224, 1]}]
    mesh_results = inference_image_based_model(mesh_model, frames_iter,
                                               person_results)
    pred_cams = mesh_results[0]['camera'][None]
    verts = mesh_results[0]['vertices'][None]
    bboxes_xy = mesh_results[0]['bbox'][None]
    smooth_process(verts.repeat(20, 0))
    speed_up_process(torch.ones(100, 24, 3, 3))
    get_speed_up_interval('deciwatch')
    _, _ = convert_verts_to_cam_coord(verts, pred_cams, bboxes_xy)


def test_inference_video_based_model():
    device_name = 'cpu'
    config = mmengine.Config.fromfile('configs/vibe/resnet50_vibe_pw3d.py')
    config.extractor.checkpoint = None
    config.extractor.backbone.norm_cfg = dict(type='BN', requires_grad=True)
    mesh_model, extractor = init_model(config, None, device=device_name)

    frames_iter = np.ones([224, 224, 3])
    person_results = [{'track_id': 0, 'bbox': [0, 0, 224, 224, 1]}]
    person_results = feature_extract(extractor, frames_iter, person_results)
    person_results_list = [person_results]
    feature_results_seq = extract_feature_sequence(
        person_results_list, frame_idx=0, causal=True, seq_len=16, step=1)

    inference_video_based_model(
        mesh_model, extracted_results=feature_results_seq, with_track_id=True)

    inference_video_based_model(
        mesh_model,
        extracted_results=feature_results_seq,
        with_track_id=True,
        causal=False)

    inference_video_based_model(
        mesh_model, extracted_results=feature_results_seq, with_track_id=False)


def test_process_mmdet_results():
    result = BaseDataElement(
        pred_instances=InstanceData(
            bboxes=torch.tensor([[0., 0, 100, 100], [0, 0, 50, 50],
                                 [0, 0, 20, 20]]),
            scores=torch.tensor([0.99, 0.5, 0.99]),
            labels=torch.tensor([0, 0, 1])))
    persons = process_mmdet_results(result, cat_id=1, bbox_thr=0.9)
    assert len(persons) == 1
    np.testing.assert_allclose(persons[0]['bbox'], [0, 0, 100, 100, 0.99])
    assert len(process_mmdet_results(result, cat_id=1)) == 2
    assert process_mmdet_results(result, cat_id=1, bbox_thr=0.999) == []


def test_convert_crop_cam_to_orig_img():
    pred_cam = np.ones([10, 10, 10, 3])
    bbox = np.ones([10, 10, 5])
    img_width, img_height = 224, 224
    convert_crop_cam_to_orig_img(
        pred_cam, bbox, img_width, img_height, bbox_format='xyxy')
    convert_crop_cam_to_orig_img(
        pred_cam, bbox, img_width, img_height, bbox_format='xywh')
    convert_crop_cam_to_orig_img(
        pred_cam, bbox, img_width, img_height, bbox_format='cs')
    with pytest.raises(ValueError):
        convert_crop_cam_to_orig_img(
            pred_cam, bbox, img_width, img_height, bbox_format='xy')


def test_prepare_frames():
    image_path = 'demo/resources/S1_Directions_1.54138969_000001.jpg'
    prepare_frames(image_path)

    video_path = 'demo/resources/single_person_demo.mp4'
    prepare_frames(video_path)

    image_folder = 'demo/resources/'
    prepare_frames(image_folder)


def test_process_tracking_results():
    frame = BaseDataElement(
        pred_track_instances=InstanceData(
            bboxes=torch.tensor([[0., 0, 100, 100], [0, 0, 50, 50]]),
            scores=torch.tensor([0.99, 0.95]),
            instances_id=torch.tensor([3, 1])))
    persons, max_track_id, num = process_tracking_results([frame],
                                                          max_track_id=0,
                                                          bbox_thr=0.9)
    assert [p['track_id'] for p in persons] == [1, 3]
    assert max_track_id == 3 and num == 2


def test_assign_track_ids():

    def person(x):
        return dict(
            bbox=np.array([x, 0, x + 10, 10, 1.]), keypoints=np.ones((17, 3)))

    first, next_id = assign_track_ids([person(0), person(50)], [], 0)
    assert [p['track_id'] for p in first] == [0, 1] and next_id == 2
    second, next_id = assign_track_ids(
        [person(51), person(1), person(200)], first, next_id)
    assert [p['track_id'] for p in second] == [1, 0, 2] and next_id == 3


def test_expose_inference_image_based_model():
    device_name = 'cpu'
    config = mmengine.Config.fromfile('configs/expose/expose.py')
    config.model.backbone.norm_cfg = dict(type='BN', requires_grad=True)
    mesh_model, _ = init_model(config, None, device=device_name)

    frames_iter = np.ones([224, 224, 3])
    person_results = [{'track_id': 0, 'bbox': [0, 0, 224, 224, 1]}]
    mesh_results = inference_image_based_model(mesh_model, frames_iter,
                                               person_results)
    pred_cams = mesh_results[0]['camera'][None]
    verts = mesh_results[0]['vertices'][None]
    bboxes_xy = mesh_results[0]['bbox'][None]
    _, _ = convert_verts_to_cam_coord(verts, pred_cams, bboxes_xy)
    assert mesh_results[0]['param']['right_hand_pose'].shape == (15, 3, 3)
