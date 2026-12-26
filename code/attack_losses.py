"""All-class, truck-region attack losses based on TACO equations 7--13.

Decoded boxes and the GT box must use the same letterboxed pixel coordinates.
Selection thresholds are hard masks; selected probabilities and IoUs retain
gradients. No confidence threshold or NMS is applied before the class loss.
"""
import torch
import torch.nn.functional as F


def box_overlap(boxes, target):
    """Return IoP and IoU for xyxy boxes [...,4] against one xyxy target."""
    size = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0)
    area = size.prod(-1)
    target_area = (target[2:] - target[:2]).clamp_min(0).prod()
    intersection = (torch.minimum(boxes[..., 2:], target[2:]) -
                    torch.maximum(boxes[..., :2], target[:2])).clamp_min(0).prod(-1)
    return intersection / area.clamp_min(1e-9), intersection / (area + target_area - intersection).clamp_min(1e-9)


def mask_target_box(mask):
    ys, xs = torch.where(mask.squeeze() > .5)
    if xs.numel() == 0:
        raise ValueError('Empty truck mask')
    return torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float()


def letterbox_target(target, original_hw, size):
    """Match the rounded image dimensions used by letterbox_tensor exactly."""
    h, w = original_hw
    ratio = min(size / h, size / w)
    nh, nw = round(h * ratio), round(w * ratio)
    scale = target.new_tensor([nw / w, nh / h, nw / w, nh / h])
    offset = target.new_tensor([(size-nw)//2, (size-nh)//2] * 2)
    return target * scale + offset


def all_class_iop_loss(output, target, class_count=80, iop_threshold=.6, iou_threshold=.45):
    prediction = output[0] if isinstance(output, (tuple, list)) else output
    if not isinstance(prediction, torch.Tensor) or prediction.ndim != 3 or prediction.shape[:2] != (1, 4 + class_count):
        raise ValueError('Expected one YOLOv8 decoded [1,4+classes,anchors] output')
    if not torch.isfinite(prediction).all():
        raise ValueError('Nonfinite YOLO predictions')
    xywh = prediction[0, :4].T
    boxes = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], -1)
    scores = prediction[0, 4:].T
    if scores.detach().min() < 0 or scores.detach().max() > 1:
        raise ValueError('Expected decoded class probabilities')
    iop, iou = box_overlap(boxes, target.to(boxes))
    selected = iop.detach() > iop_threshold
    localized = iou.detach() > iou_threshold
    # Sum across all classes and selected candidates, as in Eq. 8, not a mean.
    class_loss = -torch.log1p(-scores.clamp(max=1 - 1e-6))[selected].sum()
    iou_loss = iou[localized].sum()
    maximum = scores[selected].amax() if selected.any() else scores.sum() * 0
    return class_loss, iou_loss, maximum, int(selected.sum()), int(localized.sum())


def convolutional_smooth_loss(texture, kernel=3):
    """Eq.12 neighborhood squared differences and Eq.13 spatial mean.

    RGB differences are treated as squared vector norms. Circular padding
    matches repeat UV; neither RGB convention nor edge padding is specified
    by the paper. Explicit shifts avoid the normalized-kernel ambiguity in
    the paper's convolution rewrite (Eq.14).
    """
    if texture.ndim != 4 or kernel < 1 or kernel % 2 != 1:
        raise ValueError('Expected BCHW texture and a positive odd kernel')
    radius = kernel // 2
    padded = F.pad(texture, (radius,) * 4, mode='circular')
    h, w = texture.shape[-2:]
    squared = torch.zeros_like(texture[:, :1])
    for y in range(kernel):
        for x in range(kernel):
            if y == radius and x == radius:
                continue
            delta = texture - padded[..., y:y+h, x:x+w]
            squared = squared + delta.square().sum(1, keepdim=True)
    return (torch.sqrt(squared + 1e-12) - 1e-6).mean()


def region_detections(detections, target, iop_threshold=.6):
    """Report all classes in the target region, including small inner boxes."""
    selected = []
    for detection in detections:
        box = torch.tensor(detection['xyxy'], dtype=torch.float64)
        iop, iou = box_overlap(box, torch.tensor(target, dtype=torch.float64))
        if float(iop) > iop_threshold:
            selected.append(dict(detection, target_iop=float(iop), target_iou=float(iou)))
    return {'detections': selected, 'count': len(selected),
            'max_confidence': max((d['confidence'] for d in selected), default=0.),
            'no_region_detections': not selected}
