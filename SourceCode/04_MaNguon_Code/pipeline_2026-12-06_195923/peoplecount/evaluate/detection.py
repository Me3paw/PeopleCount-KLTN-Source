"""Detection scoring (FR-034, FR-036; DEC-095/111/112).

One rule for MOT17, MOT20 and CCTV (MOT17 by our choice, disclosed): per frame, all result
boxes are matched to all labelled boxes by the Hungarian algorithm at IoU >= 0.5 (MOT20
§4.1.2-4.1.3); result boxes matched to a class 2, 7, 8 or 12 label with IoU above 0.75 are
removed (we follow TrackEval's structure: match, then remove those matched to a distractor);
only class-1 labels not marked zero are scored. Ignored CCTV boxes are class 8.

Precision and recall are at confidence 0.25 (DEC-111) from a Hungarian match at IoU >= 0.5.
AP at IoU 0.5 and 0.5:0.95 uses Ultralytics' matching and ap_per_class over all cached boxes,
the code that scored the detectors in training. Strata (DEC-112): density gives precision and
recall per frame stratum; visibility gives recall only; size gives recall by labelled box and
precision by predicted box, with COCO's area bounds 32^2 and 96^2.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .groundtruth import DISTRACTORS, iou_matrix

OPERATING_CONF = 0.25
MATCH_IOU = 0.5
DISTRACTOR_IOU = 0.75
NA = 'n/a'


def density_stratum(n):
    if n <= 0:
        return 'none'
    return 'sparse' if n <= 5 else ('medium' if n <= 15 else 'dense')


def visibility_stratum(v):
    return 'light' if v > 0.8 else ('medium' if v >= 0.4 else 'heavy')


def size_stratum(box):
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    return 'small' if area < 32 ** 2 else ('medium' if area < 96 ** 2 else 'large')


def remove_distractor_matches(pred_xyxy, gt_xyxy, gt_cls):
    """Keep-mask of result boxes after the DEC-095 step 2 (TrackEval structure)."""
    keep = np.ones(len(pred_xyxy), bool)
    if not len(pred_xyxy) or not len(gt_xyxy):
        return keep
    iou = iou_matrix(gt_xyxy, pred_xyxy)
    score = np.where(iou >= MATCH_IOU - 1e-12, iou, 0.0)
    r, c = linear_sum_assignment(-score)
    for g, p in zip(r, c):
        if score[g, p] > 0 and gt_cls[g] in DISTRACTORS and iou[g, p] > DISTRACTOR_IOU:
            keep[p] = False
    return keep


def _hungarian_tp(gt_xyxy, pred_xyxy):
    """Matched (gt index, pred index) pairs at IoU >= 0.5."""
    if not len(gt_xyxy) or not len(pred_xyxy):
        return []
    iou = iou_matrix(gt_xyxy, pred_xyxy)
    score = np.where(iou >= MATCH_IOU - 1e-12, iou, 0.0)
    r, c = linear_sum_assignment(-score)
    return [(int(g), int(p)) for g, p in zip(r, c) if score[g, p] > 0]


def _ultralytics_correct(gt_xyxy, pred_xyxy, iouv):
    """Ultralytics' default (non-scipy) match_predictions, one class."""
    correct = np.zeros((len(pred_xyxy), len(iouv)), bool)
    if not len(gt_xyxy) or not len(pred_xyxy):
        return correct
    iou = iou_matrix(gt_xyxy, pred_xyxy)
    for i, t in enumerate(iouv):
        matches = np.array(np.nonzero(iou >= t)).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


def _pr(tp, fp, fn):
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp / (tp + fp) if tp + fp else NA,
            'recall': tp / (tp + fn) if tp + fn else NA}


def score(det_per_frame, gt, operating_conf=OPERATING_CONF):
    """det_per_frame: [(xyxy, conf)] for the frames of gt (0-based, same length)."""
    from ultralytics.utils.metrics import ap_per_class

    iouv = np.linspace(0.5, 0.95, 10)
    scored_mask = gt.scored()
    tp_rows, conf_all = [], []
    n_targets = 0
    strata = {'density': {}, 'visibility': {}, 'size_true': {}, 'size_pred': {}}
    totals = [0, 0, 0]

    def add(table, key, field, n=1):
        table.setdefault(key, {'tp': 0, 'fp': 0, 'fn': 0, 'units': 0})[field] += n

    for f in range(gt.n_frames):
        xyxy, conf = det_per_frame[f]
        idx = gt.at(f)
        g_all, g_cls = gt.xyxy[idx], gt.cls[idx]
        keep = remove_distractor_matches(xyxy, g_all, g_cls)
        xyxy_k, conf_k = xyxy[keep], conf[keep]
        sc = idx[scored_mask[idx]]
        g = gt.xyxy[sc]
        n_targets += len(g)
        # AP over all cached boxes (Ultralytics matching).
        tp_rows.append(_ultralytics_correct(g, xyxy_k, iouv))
        conf_all.append(conf_k)
        # Operating point.
        op = conf_k >= operating_conf
        p_op = xyxy_k[op]
        pairs = _hungarian_tp(g, p_op)
        matched_g = {a for a, _ in pairs}
        matched_p = {b for _, b in pairs}
        tp, fp, fn = len(pairs), len(p_op) - len(pairs), len(g) - len(pairs)
        totals[0] += tp
        totals[1] += fp
        totals[2] += fn
        dk = density_stratum(len(g))
        add(strata['density'], dk, 'tp', tp)
        add(strata['density'], dk, 'fp', fp)
        add(strata['density'], dk, 'fn', fn)
        strata['density'][dk]['units'] += 1
        for k in range(len(g)):
            hit = 'tp' if k in matched_g else 'fn'
            vk = visibility_stratum(gt.vis[sc][k])
            add(strata['visibility'], vk, hit)
            strata['visibility'][vk]['units'] += 1
            sk = size_stratum(g[k])
            add(strata['size_true'], sk, hit)
            strata['size_true'][sk]['units'] += 1
        for k in range(len(p_op)):
            sk = size_stratum(p_op[k])
            add(strata['size_pred'], sk, 'tp' if k in matched_p else 'fp')
            strata['size_pred'][sk]['units'] += 1
    tp_all = np.concatenate(tp_rows) if tp_rows else np.zeros((0, 10), bool)
    conf_cat = np.concatenate(conf_all) if conf_all else np.zeros(0)
    ap50 = ap5095 = NA
    if n_targets and len(conf_cat):
        res = ap_per_class(tp_all, conf_cat, np.zeros(len(conf_cat)), np.zeros(n_targets))
        ap = res[5]
        ap50, ap5095 = float(ap[0, 0]), float(ap[0].mean())
    out = {'operating_conf': operating_conf, **_pr(*totals), 'ap50': ap50, 'ap50_95': ap5095,
           'targets': n_targets, 'strata': []}
    for kind, table in strata.items():
        for key, v in sorted(table.items()):
            row = {'stratum': kind, 'value': key, 'units': v['units'], 'tp': v['tp'], 'fp': v['fp'], 'fn': v['fn']}
            if kind == 'density':
                row.update(precision=_pr(v['tp'], v['fp'], v['fn'])['precision'],
                           recall=_pr(v['tp'], v['fp'], v['fn'])['recall'])
            elif kind in ('visibility', 'size_true'):
                row.update(precision=NA, recall=_pr(v['tp'], 0, v['fn'])['recall'])
            else:   # size_pred: precision by predicted box size
                row.update(precision=_pr(v['tp'], v['fp'], 0)['precision'], recall=NA)
            out['strata'].append(row)
    return out
