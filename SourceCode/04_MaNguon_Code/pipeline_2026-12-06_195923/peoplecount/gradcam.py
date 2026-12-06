"""A13 per-box Grad-CAM for D3 and D4 (DEC-075; research R7).

Grad-CAM (Selvaraju et al., ICCV 2017) weights a feature map's channels by the mean gradient of
a target score and keeps the positive part. The paper defines targets for classifiers; ours is
the person score of one box (DEC-075, our adaptation): among the prediction positions (anchors)
whose decoded box overlaps the chosen box at IoU >= 0.5, the one with the highest person score
(the prediction NMS keeps), or the best-overlapping anchor when none reaches 0.5. The feature map is the
neck output that feeds the Detect head at that anchor's stride, the same layer for D3 and D4.
Maps use the jet colormap and per-map min-max normalisation, on the same frames for D3 and D4.
Implemented with PyTorch hooks on the frozen checkpoints; no new package. D5-D7 have no
feature maps of their own (WBF), so they are explained by their two components.

Cases (rule-chosen on the H6 clips, from D3's cached detections at confidence 0.25 matched to
the ground truth at IoU 0.5): the highest-confidence true positive, the highest-confidence false
positive, the largest missed box and the largest heavy-occlusion box (visibility 0.3). D4 is
explained on the same frame and the same box. Panels hold CCTV pixels and stay local.
"""
from pathlib import Path

import numpy as np

from . import io, video
from .evaluate import detection, groundtruth

OPERATING = 0.25


def load_model(detector):
    from ultralytics import YOLO
    video.register_cbam()
    (src,) = video.detector_sources(detector)
    if io.sha256(src['checkpoint']) != src['checkpoint_sha256']:
        raise io.PipelineError(f'{detector} checkpoint hash mismatch')
    m = YOLO(str(src['checkpoint'])).model
    m.eval()
    return m, src['settings']['imgsz']


def letterbox(img, imgsz):
    """Ultralytics' rect letterbox as in prediction: (tensor, ratio, (pad_w, pad_h))."""
    import cv2
    import torch
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    pw, ph = (imgsz - nw) % 32 / 2 if nw < imgsz else 0, (imgsz - nh) % 32 / 2 if nh < imgsz else 0
    im = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(ph - 0.1)), int(round(ph + 0.1))
    left, right = int(round(pw - 0.1)), int(round(pw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    t = torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
    return t, r, (left, top)


def _iou(a, b):
    x1, y1 = np.maximum(a[:, 0], b[0]), np.maximum(a[:, 1], b[1])
    x2, y2 = np.minimum(a[:, 2], b[2]), np.minimum(a[:, 3], b[3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / np.maximum(area, 1e-9)


def cam_for_box(model, img, box, imgsz, device):
    """Heatmap (H x W, 0-1) for the person score of the anchor best matching box (frame pixels)."""
    import torch
    import torch.nn.functional as F
    model = model.to(device)
    head = model.model[-1]
    feats = {}
    hooks = [model.model[i].register_forward_hook(lambda m, i_, o, k=i: feats.__setitem__(k, o)) for i in head.f]
    x, r, (pl, pt) = letterbox(img, imgsz)
    x = x.to(device).requires_grad_(True)       # a graph exists even if the weights are frozen
    try:
        with torch.enable_grad():
            out = model(x)
            y = out[0] if isinstance(out, (list, tuple)) else out          # [1, 4 + nc, anchors]
            for v in feats.values():
                v.retain_grad()
            xywh = y[0, :4].detach().cpu().numpy().T
            boxes = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                              xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
            target = np.array([box[0] * r + pl, box[1] * r + pt, box[2] * r + pl, box[3] * r + pt])
            ious = _iou(boxes, target)
            scores = y[0, 4].detach().cpu().numpy()
            near = np.nonzero(ious >= 0.5)[0]
            # the prediction NMS would keep for this box: the highest person score among the
            # anchors overlapping it (IoU >= 0.5); the best-overlapping anchor if none does
            k = int(near[np.argmax(scores[near])]) if len(near) else int(np.argmax(ious))
            score = y[0, 4, k]                                             # person is class 0
            model.zero_grad()
            score.backward()
        sizes = [feats[i].shape[2] * feats[i].shape[3] for i in head.f]
        level = int(np.searchsorted(np.cumsum(sizes), k, side='right'))
        A = feats[head.f[level]]
        g = A.grad
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        h, wd = img.shape[:2]
        cam = cam[pt:pt + int(round(h * r)), pl:pl + int(round(wd * r))]
        import cv2
        cam = cv2.resize(cam, (wd, h))
        lo, hi = float(cam.min()), float(cam.max())
        cam = (cam - lo) / (hi - lo) if hi > lo else np.zeros_like(cam)
        return cam, {'anchor': k, 'level': level, 'layer': int(head.f[level]), 'score': float(score.detach().cpu()),
                     'anchor_iou': float(_iou(boxes[k:k + 1], target)[0])}
    finally:
        for hk in hooks:
            hk.remove()


def pick_cases(cache, gt):
    """The four rule-chosen cases from D3's detections on one clip's H6 ground truth."""
    det = cache.per_frame()
    keep = gt.scored()
    best = {'TP': None, 'FP': None, 'FN': None, 'occluded': None}
    for f in range(gt.n_frames):
        xyxy, conf = det[f]
        m = conf >= OPERATING
        p, c = np.asarray(xyxy)[m], np.asarray(conf)[m]
        sel = keep & (gt.frame == f)
        g = gt.xyxy[sel]
        vis = gt.vis[sel]
        matched_p, matched_g = set(), set()
        if len(p) and len(g):
            iou = groundtruth.iou_matrix(g, p)
            from scipy.optimize import linear_sum_assignment
            ri, ci = linear_sum_assignment(-iou)
            for i, j in zip(ri, ci):
                if iou[i, j] >= 0.5:
                    matched_g.add(i)
                    matched_p.add(j)
        for j in range(len(p)):
            kind = 'TP' if j in matched_p else 'FP'
            if best[kind] is None or c[j] > best[kind]['conf']:
                best[kind] = {'frame': f, 'box': p[j].tolist(), 'conf': float(c[j])}
        for i in range(len(g)):
            area = float((g[i, 2] - g[i, 0]) * (g[i, 3] - g[i, 1]))
            if i not in matched_g and (best['FN'] is None or area > best['FN']['area']):
                best['FN'] = {'frame': f, 'box': g[i].tolist(), 'area': area}
            if vis[i] <= 0.3 and (best['occluded'] is None or area > best['occluded']['area']):
                best['occluded'] = {'frame': f, 'box': g[i].tolist(), 'area': area, 'detected': i in matched_g}
    return best


def frame_at(video_path, f):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise io.PipelineError(f'cannot read frame {f} of {video_path}')
    return img


def panels(clips, caches, out, device=0):
    """clips: {clip_id: (video path, gt path, n_frames)}; caches: {'D3': folder}. Writes PNGs and a CSV."""
    import cv2
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = {d: load_model(d) for d in ('D3', 'D4')}
    rows = []
    for clip, (vid, gtp, n) in clips.items():
        gt = groundtruth.read_gt(gtp, n)
        cases = pick_cases(io.Cache(caches['D3']).load(clip), gt)
        for kind, case in cases.items():
            if case is None:
                continue
            img = frame_at(vid, case['frame'])
            tiles = []
            for d, (m, imgsz) in models.items():
                cam, info = cam_for_box(m, img, case['box'], imgsz, device)
                heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
                tile = cv2.addWeighted(img, 0.5, heat, 0.5, 0)
                x1, y1, x2, y2 = (int(v) for v in case['box'])
                cv2.rectangle(tile, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(tile, f'{d} {kind} score {info["score"]:.2f}', (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                tiles.append(tile)
                rows.append({'clip': clip, 'case': kind, 'detector': d, 'frame': case['frame'], 'box': case['box'], **info})
            cv2.imwrite(str(out / f'{clip}_{kind}.png'), np.concatenate(tiles, axis=1))
    return rows
