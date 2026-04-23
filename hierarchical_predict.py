import os
import cv2
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes, xywh2xyxy
from torchvision.ops import nms as torchvision_nms
import config as conf
import utils


class HierarchyPredictor:
    """
    Wraps hierarchy data and provides enriched inference on raw class scores.

    Usage:
        hp = HierarchyPredictor(conf.hierarchy_path, conf.leaf_nodes, conf.num_nodes)
        detections = predict_image(model.model, img_path, ...)
        detections = hp.enrich(detections)

    Each detection gains three new keys:
        'reranked_leaf'  : {'cls': int, 'conf': float}
            Leaf class chosen after multiplying leaf scores by mean ancestor score.
        'hierarchy_path' : list of {'level': int, 'node': int, 'name': str, 'score': float}
            Ancestral path root → leaf of the reranked prediction.
        'level_preds'    : dict {level: {'node': int, 'name': str, 'score': float}}
            Independent argmax prediction at every depth level.
    """

    def __init__(self, hierarchy_path, leaf_nodes, num_nodes):
        hierarchy = torch.load(hierarchy_path)
        self.parent_map      = hierarchy['parent_map']
        self.ancestor_matrix = hierarchy['ancestor_matrix']   # [leaf_nodes, num_nodes]
        self.leaf_nodes      = leaf_nodes
        self.num_nodes       = num_nodes

        self.depth_map, self.level_to_nodes, self._children, self._root = utils.build_level_map(self.parent_map, num_nodes, leaf_nodes)

        # Precompute ancestor index tensors per leaf for fast re-ranking
        self._anc_idx = {
            cls: self.ancestor_matrix[cls].nonzero(as_tuple=True)[0]
            for cls in range(leaf_nodes)
        }

        # Padded children tensor for vectorised batch traversal: [num_nodes, max_children]
        # Padding value = -1 (invalid child)
        max_ch = max((len(v) for v in self._children.values()), default=1)
        children_padded = torch.full((num_nodes, max_ch), -1, dtype=torch.long)
        for node, ch_list in self._children.items():
            if ch_list:
                children_padded[node, :len(ch_list)] = torch.tensor(ch_list, dtype=torch.long)
        self._children_padded = children_padded   # [num_nodes, max_children]
        self._max_depth = max(self.depth_map) + 1

    def _topdown_predict_batch(self, scores_batch, conf_thresh=0.5):
        """
        Vectorised top-down traversal for a batch of anchors.

        Args:
            scores_batch : [K, num_nodes] sigmoid scores (on any device)
            conf_thresh  : minimum child score to keep descending

        Returns:
            nodes : LongTensor [K] — final predicted node per anchor
        """
        device = scores_batch.device
        ch_pad = self._children_padded.to(device)   # [num_nodes, max_ch]

        K = scores_batch.shape[0]
        curr = torch.full((K,), self._root, dtype=torch.long, device=device)
        stopped = torch.zeros(K, dtype=torch.bool, device=device)

        for _ in range(self._max_depth):
            if stopped.all():
                break

            children = ch_pad[curr]                        # [K, max_ch]
            valid    = children >= 0                       # [K, max_ch]
            is_leaf  = ~valid.any(dim=1)                  # [K] — curr is a leaf

            ch_clamped   = children.clamp(min=0)          # avoid -1 index
            child_scores = scores_batch.gather(1, ch_clamped)   # [K, max_ch]
            child_scores[~valid] = -1.0                   # mask padding

            best_score, best_idx = child_scores.max(dim=1)              # [K]
            best_child = children.gather(1, best_idx.unsqueeze(1)).squeeze(1)  # [K]

            should_stop = is_leaf | (best_score < conf_thresh) | stopped
            stopped    |= should_stop
            curr        = torch.where(should_stop, curr, best_child)

        return curr   # [K]

    def _topdown_predict(self, all_scores, conf_thresh=0.5):
        """
        Greedy top-down traversal from root following the dendrogram.

        At each node:
        1. Look at all direct children and pick the highest-scoring one.
        2. If its score >= conf_thresh, descend into it.
        3. Otherwise stop — current node is the final prediction.

        Args:
            all_scores     : 1-D tensor of length num_nodes (sigmoid scores)
            conf_thresh : minimum score to keep descending

        Returns:
            node : int  — final predicted node (leaf or internal)
            path : list of dicts — one entry per visited node:
                    { 'level', 'node', 'name', 'score', 'stopped' }
                'stopped' is True on the node where traversal halted.
        """
        node = self._root
        path = []

        while True:
            path.append({
                'level'  : self.depth_map[node],
                'node'   : node,
                'name'   : utils.CLASS_NAMES.get(node, f'node_{node}'),
                'score'  : float(all_scores[node]),
                'stopped': False,
            })

            children = self._children.get(node, [])
            if not children:                          # leaf — nowhere deeper to go
                break

            child_scores = all_scores[children]
            best_idx     = int(child_scores.argmax().item())
            best_child   = children[best_idx]
            best_score   = float(child_scores[best_idx])

            if best_score < conf_thresh:           # not confident enough, stop
                path[-1]['stopped'] = True
                break

            node = best_child                         # descend

        return node, path
    
    def _rerank_leaf(self, all_scores):
        """Multiply each leaf score by mean of its ancestor scores."""
        leaf_sc  = all_scores[:self.leaf_nodes].clone()
        combined = leaf_sc.clone()
        for cls in range(self.leaf_nodes):
            anc = self._anc_idx[cls]
            if len(anc):
                combined[cls] = leaf_sc[cls] * all_scores[anc].mean()
        best = int(combined.argmax().item())
        return best, float(combined[best])

    def _ancestral_path(self, leaf_cls, all_scores):
        """Walk parent_map from leaf to root, return path root → leaf."""
        path, node = [], leaf_cls
        while True:
            path.append({
                'level': self.depth_map[node],
                'node' : node,
                'name' : utils.CLASS_NAMES.get(node, f'node_{node}'),
                'score': float(all_scores[node]),
            })
            if node not in self.parent_map:
                break
            node = self.parent_map[node]
        path.reverse()   # root first
        return path

    def _level_preds(self, all_scores):
        """For each depth level pick the highest-scoring node independently."""
        preds = {}
        for level, nodes in self.level_to_nodes.items():
            scores   = all_scores[nodes]
            best_idx = int(scores.argmax().item())
            best_node = nodes[best_idx]
            preds[level] = {
                'node' : best_node,
                'name' : utils.CLASS_NAMES.get(best_node, f'node_{best_node}'),
                'score': float(scores[best_idx]),
            }
        return preds

    def enrich(self, detections, topdown_threshold=0.5):
        for det in detections:
            all_scores = torch.tensor(det['leaf_scores'] + det['parent_scores'])

            reranked_cls, reranked_conf = self._rerank_leaf(all_scores)
            det['reranked_leaf']  = {'cls': reranked_cls, 'conf': reranked_conf}
            det['hierarchy_path'] = self._ancestral_path(reranked_cls, all_scores)
            det['level_preds']    = self._level_preds(all_scores)

            td_node, td_path = self._topdown_predict(all_scores, topdown_threshold)
            det['topdown'] = {
                'node'   : td_node,
                'name'   : utils.CLASS_NAMES.get(td_node, f'node_{td_node}'),
                'score'  : float(all_scores[td_node]),
                'is_leaf': td_node < self.leaf_nodes,
                'path'   : td_path,
            }
        return detections


model_path = "/home/soumen/RASOI_v2/runs/detect/train/weights/best.pt"
data_path = "/home/soumen/RASOI_v2/train data_v3/val/images"
ann_path = "/home/soumen/RASOI_v2/train data_v3/test/labels"

model = YOLO(model_path, task='detect')

def draw_detections(img_path, detections, save_path):
    img  = cv2.imread(img_path)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # one colour per hierarchy level (up to 13 levels)
    level_colours = [
        (200, 200, 200), (180, 220, 255), (100, 200, 255), (0, 215, 255),
        (0, 200, 180),   (0, 220, 100),   (0, 255, 80),    (80, 255, 0),
        (200, 255, 0),   (255, 220, 0),   (255, 160, 0),   (255, 80, 0),
        (255, 0, 80),
    ]

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]

        is_fallback = det.get('prediction_level') == 'parent'

        # yellow = leaf pred, orange = topdown stopped early, red = parent fallback
        if is_fallback:
            box_colour = (0, 0, 220)
        elif det['topdown']['is_leaf']:
            box_colour = (0, 215, 255)
        else:
            box_colour = (0, 140, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), box_colour, 2)

        final  = det['topdown']['path'][-1]
        text   = f"L{final['level']}: {final['name']}  {final['score']:.2f}"
        if is_fallback:
            text = f"[P] {text}"                          # mark parent fallback
        colour = level_colours[min(final['level'], len(level_colours) - 1)]

        (tw, th), _ = cv2.getTextSize(text, font, 0.55, 1)
        label_y = y1 - th - 6 if y1 - th - 6 > 0 else y2 + th + 4
        cv2.rectangle(img, (x1, label_y - th - 3), (x1 + tw + 6, label_y + 3), colour, -1)
        cv2.putText(img, text, (x1 + 3, label_y), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.imwrite(save_path, img)
    print(f"Saved: {save_path}")

def predict_image(model_obj, img_path, hp, conf_thresh=0.25, iou_thresh=0.7,
                  topdown_threshold=0.5, imgsz=640, device='cpu', topk=5):
    """
    Hierarchy-aware detection pipeline:

      Step 1 — Filter anchors: keep only anchors where max(all 125 scores) >= conf_thresh.
               These anchors are assumed to contain objects.
      Step 2 — Top-down hierarchical traversal per anchor: starting from root,
               descend greedily while the best child score >= topdown_threshold.
               The node where traversal stops is the predicted class for that anchor.
      Step 3 — NMS with class-offset trick using the hierarchy-resolved class ids,
               so only boxes assigned the same hierarchy node suppress each other.
    """
    leaf_nodes = hp.leaf_nodes

    # ── Preprocess ────────────────────────────────────────────────────────────
    img_bgr    = cv2.imread(img_path)
    orig_shape = img_bgr.shape[:2]
    lb         = LetterBox(imgsz, auto=True, stride=32)
    img_t      = torch.from_numpy(lb(image=img_bgr)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    img_t      = img_t.to(device)

    # ── Inference ─────────────────────────────────────────────────────────────
    model_obj.eval()
    with torch.no_grad():
        raw_out = model_obj(img_t)              # [1, 4+nc, anchors]

    pred_raw   = raw_out[0][0]                  # [4+nc, anchors]
    boxes_xyxy = xywh2xyxy(pred_raw[:4, :].T)  # [anchors, 4] letterbox xyxy
    all_scores = pred_raw[4:, :].T.sigmoid()   # [anchors, 125]

    # ── Step 1: Filter anchors by confidence ─────────────────────────────────
    max_conf, _ = all_scores.max(dim=1)         # [anchors]
    keep_mask   = max_conf >= conf_thresh
    boxes_filt  = boxes_xyxy[keep_mask]         # [K, 4]
    scores_filt = all_scores[keep_mask]         # [K, 125]

    if len(boxes_filt) == 0:
        return []

    # ── Step 2: Top-down hierarchy traversal per anchor (vectorised) ─────────
    # Single batch call replaces the per-anchor Python loop.
    hier_cls  = hp._topdown_predict_batch(scores_filt, topdown_threshold)  # [K]
    hier_conf = scores_filt.gather(1, hier_cls.unsqueeze(1)).squeeze(1)    # [K]

    # ── Step 3: NMS with class-offset trick ──────────────────────────────────
    # Offset boxes by hierarchy-resolved class id so only same-node boxes
    # can suppress each other — different nodes never overlap after offset.
    max_wh   = 7680
    offsets  = hier_cls.float() * max_wh
    boxes_os = boxes_filt + offsets.unsqueeze(1)   # [K, 4] offset xyxy

    keep = torchvision_nms(boxes_os, hier_conf, iou_thresh)
    keep = keep[:300]

    # ── Step 4: Class-agnostic NMS — suppress overlapping boxes, keep highest conf ──
    kept_boxes    = boxes_filt[keep]
    kept_conf     = hier_conf[keep]
    agnostic_keep = torchvision_nms(kept_boxes, kept_conf, iou_thresh)
    keep          = keep[agnostic_keep]

    # ── Scale to original image and build output ──────────────────────────────
    final_boxes = boxes_filt[keep].clone()
    scale_boxes(img_t.shape[2:], final_boxes, orig_shape)

    detections = []
    for i, ki in enumerate(keep.tolist()):
        all_s    = scores_filt[ki]
        leaf_s   = all_s[:leaf_nodes]
        parent_s = all_s[leaf_nodes:]
        top_vals, top_idx = leaf_s.topk(min(topk, leaf_nodes))
        pred_node = int(hier_cls[ki].item())

        # Build traversal path only for this survivor (cheap — done once per detection)
        _, td_path = hp._topdown_predict(all_s, topdown_threshold)

        detections.append({
            'bbox'            : [round(v.item(), 1) for v in final_boxes[i]],
            'pred_cls'        : pred_node,
            'pred_conf'       : float(hier_conf[ki].item()),
            'prediction_level': 'leaf' if pred_node < leaf_nodes else 'parent',
            'topdown'         : {
                'node'   : pred_node,
                'name'   : utils.CLASS_NAMES.get(pred_node, f'node_{pred_node}'),
                'score'  : float(all_s[pred_node].item()),
                'is_leaf': pred_node < leaf_nodes,
                'path'   : td_path,
            },
            'top1'            : {'cls': int(top_idx[0]), 'conf': float(top_vals[0])},
            'topk_leaf'       : [{'cls': int(top_idx[k]), 'conf': float(top_vals[k])} for k in range(topk)],
            'leaf_scores'     : leaf_s.tolist(),
            'parent_scores'   : parent_s.tolist(),
            'all_scores'      : all_s.tolist(),
        })

    return detections

def should_use_parent_scores(det, threshold_conf=0.6, threshold_margin=0.15):
    top1_conf = det['topk_leaf'][0]['conf']
    top2_conf = det['topk_leaf'][1]['conf']
    print("")
    return top1_conf < threshold_conf or (top1_conf - top2_conf) < threshold_margin

# for f in os.listdir(data_path):
#     full_img_path = os.path.join(data_path, f)
#     full_ann_path = os.path.join(ann_path, f"{f.split('.')[0]}.txt")
#     print("Data path--------->", full_ann_path)

img_path  = "/home/soumen/RASOI_v2/train data_v3/test/images/Plate 1.jpg"
save_path = "/home/soumen/RASOI_v2/hierarchy_pred_2"

if not os.path.exists(save_path):
    os.makedirs(save_path)

hp = HierarchyPredictor(conf.hierarchy_path, conf.leaf_nodes, conf.num_nodes)


for f in os.listdir(data_path):
    if f.endswith('.jpg') or f.endswith('.png'):
        full_img_path  = os.path.join(data_path, f)
        full_save_path = os.path.join(save_path, f)
        detections = predict_image(model.model, full_img_path, hp,
                                   conf_thresh=0.55, iou_thresh=0.5,
                                   topdown_threshold=0.6)
        draw_detections(full_img_path, detections, full_save_path)

        for i, det in enumerate(detections):
            print(f"\n--- Detection {i+1}  bbox={det['bbox']} ---")
            print(f"  Flat top-1 : {utils.CLASS_NAMES.get(det['top1']['cls'])}  {det['top1']['conf']:.3f}")
            print("  Top-down traversal:")
            for step in det['topdown']['path']:
                indent = "    " + "  " * step['level']
                marker = "  <-- stopped" if step['stopped'] else ""
                print(f"{indent}L{step['level']} {step['name']}  ({step['score']:.3f}){marker}")
            leaf_tag = "(leaf)" if det['topdown']['is_leaf'] else "(internal — uncertain below)"
            print(f"  => Final: {det['topdown']['name']}  {det['topdown']['score']:.3f}  {leaf_tag}")
    