# person detector of the demos, from MMDetection
_base_ = 'mmdet::faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py'

# keep overlapping proposals, as in MMHuman3D 0.11
model = dict(test_cfg=dict(rpn=dict(nms=dict(iou_threshold=0.99))))
