"""
Custom validator for hierarchical YOLOv8 that filters to leaf classes only
"""

import torch
from torchvision.ops import box_iou
from ultralytics.models.yolo.detect import DetectionValidator
from copy import copy
from collections import deque, defaultdict
from ultralytics.utils.ops import xywh2xyxy
import config as conf
import numpy as np
from utils import CLASS_NAMES

class FoodHierarchyDetectionValidator(DetectionValidator):
    """
    Custom validator that filters predictions to leaf classes only.

    This ensures validation only considers the 63 leaf classes (0-62)
    and ignores internal node predictions (63-124).
    """
    def __init__(self, *args, hierarchy_path=None, num_nodes=None, leaf_nodes=None, device='cpu', **kwargs):
        super().__init__(*args, **kwargs)
        self.num_nodes = num_nodes
        self.leaf_nodes = leaf_nodes
        hierarchy = torch.load(hierarchy_path)
        self.parent_map = hierarchy['parent_map']
        self.ancestor_matrix = hierarchy['ancestor_matrix']
        self.level_correct = defaultdict(int)
        self.level_total = defaultdict(int)
        self.cls_level_correct = defaultdict(lambda: defaultdict(int))
        self.cls_level_total = defaultdict(lambda: defaultdict(int))
        self.device = device
        self.depth_map, self.leaf_to_ancestor, self.max_depth, self.level_to_nodes, self.level_to_parent_nodes = self._build_level_maps()
        # Precompute ancestor sets (including self) for all leaf classes — used by hF
        self._anc_sets = {
            cls: set(self.ancestor_matrix[cls].nonzero(as_tuple=True)[0].tolist()) | {cls}
            for cls in range(self.leaf_nodes)
        }
        self.hf_hp_sum = 0.0
        self.hf_hr_sum = 0.0
        self.hf_count  = 0
        self.cls_hf_hp_sum = defaultdict(float)
        self.cls_hf_hr_sum = defaultdict(float)
        self.cls_hf_count  = defaultdict(int)
        # ancestor index lists for re-ranking (excludes self)
        self._anc_idx = {
            cls: list(self.ancestor_matrix[cls].nonzero(as_tuple=True)[0].tolist())
            for cls in range(self.leaf_nodes)
        }
        # flat vs hier comparison counters
        self.flat_correct = 0
        self.hier_correct = 0
        self.cmp_total = 0
        self.flat_hf_sum = 0.0
        self.hier_hf_sum = 0.0
        self.cmp_both_correct = 0
        self.cmp_flat_only = 0
        self.cmp_hier_only = 0
        self.cmp_both_wrong = 0
        self.cls_flat_correct = defaultdict(int)
        self.cls_hier_correct = defaultdict(int)
        self.cls_cmp_total = defaultdict(int)

        print(f"Hierarchical validator: will filter to leaf classes 0-{leaf_nodes-1}")
    
    def postprocess(self, preds):
        """
        Override postprocess to filter out internal node predictions.

        Args:
            preds: Model predictions

        Returns:
            Filtered predictions with only leaf classes
        """
        raw_tensor = preds[0].clone()
        all_scores = raw_tensor[:, 4:, :].sigmoid()    # [batch, nc, N]
        # raw_tensor[:, 4 + self.leaf_nodes:, :] = -10.0
        # preds = (raw_tensor, preds[1])
        # Pre compute raw anchor boxes in xyxy for matching later
        raw_boxes_per_img = [
            xywh2xyxy(raw_tensor[si, :4, :].T) for si in range(raw_tensor.shape[0])
        ]
        #Call parent postprocess
        preds = super().postprocess(preds)
        
        # Filter predictions to only leaf classes
        # ultralytics >= 8.1: postprocess returns list[dict] with keys
        # 'bboxes' (N,4), 'conf' (N,), 'cls' (N,), 'extra' (N, ...)
        filtered_preds = []
        for si, pred in enumerate(preds):
            #print(pred['cls'])
            if pred is None or not len(pred['cls']):
                filtered_preds.append(pred)
                continue
            
            # 3. Filter to leaf classes
            mask = pred['cls'] < self.leaf_nodes
            filtered = {k: v[mask] for k, v in pred.items()}
            
            # 4. Match post-NMS boxes -> original anchors
            # NMS keeps coordinates exactly, so argmin diff = exact match
            #raw_boxes_xyxy = xywh2xyxy(raw_tensor[si, :4, :].T)    # [N, 4]
            raw_boxes_xyxy = raw_boxes_per_img[si]
            post_boxes = filtered['bboxes']
            diffs = (post_boxes.unsqueeze(1) - raw_boxes_xyxy.unsqueeze(0)).abs().sum(dim=-1)
            anchor_idx = diffs.argmin(dim=1)                       # [M]
            
            # 5. Attach all-class scores: [M, nc]
            filtered['all_scores'] = all_scores[si, :, anchor_idx].T
            filtered_preds.append(filtered)
        print("Length of filtered preds: ", len(filtered_preds))
        return filtered_preds
    
    def _build_level_maps(self):
        # BFS to compute depth of every node
        children = {i: [] for i in range(self.num_nodes)}
        for child, parent in self.parent_map.items():
            children[parent].append(child)
        
        root = next(i for i in range(self.num_nodes) if i not in self.parent_map)
        depth_map = [-1] * self.num_nodes
        depth_map[root] = 0
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for child in children[node]:
                depth_map[child] = depth_map[node] + 1
                queue.append(child)
        
        max_depth = max(depth_map)
        # For each leaf class, map depth level -> ancestor node at that level
        leaf_to_ancestor = {}
        for leaf_cls in range(self.leaf_nodes):
            anc_nodes = self.ancestor_matrix[leaf_cls].nonzero(as_tuple=True)[0].tolist()
            leaf_to_ancestor[leaf_cls] = {depth_map[n]: n for n in anc_nodes}
            leaf_to_ancestor[leaf_cls][depth_map[leaf_cls]] = leaf_cls
        
        level_to_nodes = defaultdict(list)
        level_to_parent_nodes = defaultdict(list)
        for node_id, depth in enumerate(depth_map):
            if depth >= 0:
                level_to_nodes[depth].append(node_id)
            if depth >= 0 and node_id >= self.leaf_nodes:   # parent nodes only
                level_to_parent_nodes[depth].append(node_id)
        
        return depth_map, leaf_to_ancestor, max_depth, level_to_nodes, level_to_parent_nodes
    
    def init_metrics(self, model):
        super().init_metrics(model)
        self.cls_level_correct = defaultdict(lambda: defaultdict(int))
        self.cls_level_total = defaultdict(lambda: defaultdict(int))
        self.level_correct = defaultdict(int)
        self.level_total = defaultdict(int)
        self.hf_hp_sum = 0.0
        self.hf_hr_sum = 0.0
        self.hf_count  = 0
        self.cls_hf_hp_sum = defaultdict(float)
        self.cls_hf_hr_sum = defaultdict(float)
        self.cls_hf_count  = defaultdict(int)
        
    def _hier_reranked_leaf(self, anchor_scores):
        """Re-rank leaf prediction by multiplying leaf score with mean ancestor score"""
        leaf_scores = anchor_scores[:self.leaf_nodes]
        combined = leaf_scores.clone()
        for cls in range(self.leaf_nodes):
            anc = self._anc_idx[cls]
            if anc:
                combined[cls] = leaf_scores[cls] * anchor_scores[anc].mean()
        return int(combined.argmax().item())
    
    def _update_level_metrics(self, preds, batch):
        height, width = batch['img'].shape[2:]
        scale = torch.tensor([width, height, width, height], device=self.device)
        
        # torch.save(preds, "preds.pt")
        # torch.save(batch, "batch.pt")
        
        for si, pred in enumerate(preds):
            #print('Preds shape: ', pred['cls'].shape)
            if not len(pred['cls']):
                #print(f"Warning: No predictions for sample {si}; skipping")
                continue
            
            idx = batch['batch_idx'] == si
            gt_cls = batch['cls'][idx].long()    # [M]
            gt_bboxes = batch['bboxes'][idx]     # [M, 4] normalised xywh
            
            if not len(gt_cls):
                #print(f"Warning: No GT boxes for sample {si}; skipping")
                continue
            
            gt_xyxy = xywh2xyxy(gt_bboxes) * scale
            pred_xyxy = pred['bboxes']    # [N, 4]
            pred_cls = pred['cls'].long()
            
            #print("pred_xyxy shape: ", pred_xyxy.shape)
            #print("gt_xyxy shape: ", gt_xyxy.shape)
            iou = box_iou(pred_xyxy, gt_xyxy)     # [N, M]
            #print("iou shape: ", iou.shape)
            # For each GT find the highest-IoU prediction
            best_iou, best_pred_idx = iou.max(dim=0)    # [M]
            
            for gi in range(len(gt_cls)):
                if best_iou[gi] < 0.5:
                    #print(f"Warning: GT sample {si} has low IoU ({best_iou[gi]:.3f}); skipping")
                    continue
                
                # p_cls = int(pred_cls[best_pred_idx[gi]].item())
                g_cls = int(gt_cls[gi].item())
                
                if g_cls >= self.leaf_nodes:
                    #print(f"Warning: GT class {g_cls} is not a leaf node; skipping sample {si}")
                    continue
                
                pred_idx = int(best_pred_idx[gi].item())
                if 'all_scores' not in pred:
                    #print(f"Warning: 'all_scores' not found in prediction for sample {si}")
                    continue
                anchor_scores = pred['all_scores'][pred_idx]
                
                g_anc = self.leaf_to_ancestor.get(g_cls, {})
                
                for level in range(0, self.max_depth + 1):
                    if level not in g_anc:
                        #print(f"Warning: GT class {g_cls} has no ancestor at level {level}")
                        continue
                    
                    correct_node = g_anc[level]
                    # If GT's ancestor at this level is a leaf node (shallow branch)
                    # use all nodes; otherwise use parent-only to avoid contamination
                    if correct_node >= self.leaf_nodes:
                        nodes_at_level = self.level_to_parent_nodes.get(level, [])
                    else:
                        nodes_at_level = self.level_to_nodes.get(level, [])
                    
                    if not nodes_at_level:
                        #print(f"Warning: No nodes found at level {level} for GT class {g_cls}")
                        continue
                    
                    level_scores = anchor_scores[nodes_at_level]
                    pred_node = nodes_at_level[level_scores.argmax().item()]
                    
                    self.level_total[level] += 1
                    self.cls_level_total[g_cls][level] += 1
                    if pred_node == correct_node:
                        self.level_correct[level] += 1
                        self.cls_level_correct[g_cls][level] += 1

                # Leaf accuracy separately — always uses leaf scores only
                leaf_scores = anchor_scores[:self.leaf_nodes]
                self.level_total['leaf'] += 1
                self.cls_level_total[g_cls]['leaf'] += 1
                if leaf_scores.argmax().item() == g_cls:
                    self.level_correct['leaf'] += 1
                    self.cls_level_correct[g_cls]['leaf'] += 1

                # Hierarchical F1 — compare ancestor sets of pred vs GT
                pred_leaf  = int(leaf_scores.argmax().item())
                pred_anc   = self._anc_sets.get(pred_leaf, {pred_leaf})
                gt_anc     = self._anc_sets.get(g_cls,    {g_cls})
                inter      = len(pred_anc & gt_anc)
                hp = inter / len(pred_anc)
                hr = inter / len(gt_anc)
                self.hf_hp_sum += hp
                self.hf_hr_sum += hr
                self.hf_count  += 1
                self.cls_hf_hp_sum[g_cls] += hp
                self.cls_hf_hr_sum[g_cls] += hr
                self.cls_hf_count[g_cls]  += 1
                
                # Flat vs Hier comparison
                pred_flat = int(leaf_scores.argmax().item())
                pred_hier = self._hier_reranked_leaf(anchor_scores)
                
                flat_ok = (pred_flat == g_cls)
                hier_ok = (pred_hier == g_cls)
                
                self.flat_correct += int(flat_ok)
                self.hier_correct += int(hier_ok)
                self.cmp_total += 1
                self.cls_flat_correct[g_cls] += int(flat_ok)
                self.cls_hier_correct[g_cls] += int(hier_ok)
                self.cls_cmp_total[g_cls] += 1
                if flat_ok and hier_ok:
                    self.cmp_both_correct += 1
                elif flat_ok:
                    self.cmp_flat_only += 1
                elif hier_ok:
                    self.cmp_hier_only += 1
                else:
                    self.cmp_both_wrong += 1
                
                # hF for flat prediction
                flat_anc = self._anc_sets.get(pred_flat, {pred_flat})
                inter_f = len(flat_anc & gt_anc)
                self.flat_hf_sum += inter_f / len(flat_anc) if flat_anc else 0.0
                # hF for hier prediction
                hier_anc = self._anc_sets.get(pred_hier, {pred_hier})
                inter_h = len(hier_anc & gt_anc)
                self.hier_hf_sum += inter_h / len(hier_anc) if hier_anc else 0.0
    
    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        #print("pred shape: ", len(preds))
        #print("batch shape: ", batch['batch_idx'].shape)
        self._update_level_metrics(preds, batch)
    
    def print_results(self):
        super().print_results()
        levels = list(range(self.max_depth + 1)) + ['leaf']
        print("\n=== Level-wise Hierarchical Accuracy ===")
        print(f"{'Level':>6} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
        print("-" * 40)
        for level in levels:
            total = self.level_total[level]
            correct = self.level_correct[level]
            acc = correct / total if total > 0 else 0
            print(f"  {level:>4}    {correct:>8}    {total:>8}    {acc:>10.4f}")
        
        all_classes = sorted(
            set(self.cls_level_total.keys()) |
            {c for c in range(self.leaf_nodes) if self.cls_level_total.get(c)}
        )
        # --- per-class × level matrix ---
        # col_w = 8
        # print("\n=== Per-Class Accuracy at Each Hierarchical Level ===")

        # # header
        # hdr = f"{'Class':>6} |"
        # for lv in levels:
        #     hdr += f" {str(lv):>{col_w}} |"
        # print(hdr)
        # print("-" * (8 + (col_w + 3) * len(levels)))

        # for cls in all_classes:
        #     row = f"  {CLASS_NAMES[cls]:>10} |"
        #     for lv in levels:
        #         t = self.cls_level_total[cls][lv]
        #         c = self.cls_level_correct[cls][lv]
        #         acc = c / t if t > 0 else float('nan')
        #         row += f" {acc:>{col_w}.4f} ({c}/{t})|" if t > 0 else f" {'  N/A':>{col_w}} |"
        #     print(row)

        # --- Hierarchical F1 ---
        def _hf(hp_sum, hr_sum, n):
            if n == 0:
                return 0.0, 0.0, 0.0
            hp = hp_sum / n
            hr = hr_sum / n
            hf = 2 * hp * hr / (hp + hr) if (hp + hr) > 0 else 0.0
            return hp, hr, hf

        avg_hp, avg_hr, avg_hf = _hf(self.hf_hp_sum, self.hf_hr_sum, self.hf_count)
        print("\n=== Hierarchical F1 (ancestor-set overlap) ===")
        print(f"  hP={avg_hp:.4f}  hR={avg_hr:.4f}  hF={avg_hf:.4f}  (n={self.hf_count})")

        print(f"\n{'Class':>14} {'hP':>8} {'hR':>8} {'hF':>8} {'n':>6}")
        print("-" * 48)
        for cls in all_classes:
            hp, hr, hf = _hf(self.cls_hf_hp_sum[cls], self.cls_hf_hr_sum[cls], self.cls_hf_count[cls])
            n = self.cls_hf_count[cls]
            print(f"  {CLASS_NAMES[cls]:>12}  {hp:>8.4f}  {hr:>8.4f}  {hf:>8.4f}  {n:>6}")
        
        print("\n=== Flat vs Hierarchy-Reranked Comparison ===")
        n = self.cmp_total
        if n > 0:
            print(f"  {'':20s}  {'Flat':>8}  {'Hier':>8}  {'Delta':>8}")
            print(f"  {'Leaf Accuracy':20s}  {self.flat_correct/n:>8.4f}  {self.hier_correct/n:>8.4f}  {(self.hier_correct-self.flat_correct)/n:>+8.4f}")
            print(f"  {'hF Score':20s}  {self.flat_hf_sum/n:>8.4f}  {self.hier_hf_sum/n:>8.4f}  {(self.hier_hf_sum-self.flat_hf_sum)/n:>+8.4f}")
            print(f"\n  Confusion breakdown (n={n}):")
            print(f"    Both correct : {self.cmp_both_correct:>5}  ({100*self.cmp_both_correct/n:.1f}%)")
            print(f"    Flat only    : {self.cmp_flat_only:>5}  ({100*self.cmp_flat_only/n:.1f}%)  ← hier hurts")
            print(f"    Hier only    : {self.cmp_hier_only:>5}  ({100*self.cmp_hier_only/n:.1f}%)  ← hier helps")
            print(f"    Both wrong   : {self.cmp_both_wrong:>5}  ({100*self.cmp_both_wrong/n:.1f}%)")

        print(f"\n  {'Class':>14}  {'FlatAcc':>8}  {'HierAcc':>8}  {'Delta':>8}  {'n':>6}")
        print("  " + "-" * 52)
        for cls in sorted(self.cls_cmp_total):
            n_cls = self.cls_cmp_total[cls]
            fa = self.cls_flat_correct[cls] / n_cls
            ha = self.cls_hier_correct[cls] / n_cls
            print(f"  {CLASS_NAMES[cls]:>14}  {fa:>8.4f}  {ha:>8.4f}  {ha-fa:>+8.4f}  {n_cls:>6}")
    
    
    # def print_results(self):
    #     super().print_results()
    #     print("\n=== Level-wise Hierarchical Accuracy ===")
    #     print(f"{'Level':>6} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    #     print("-" * 40)
    #     for level in range(self.max_depth + 1):
    #         total = self.level_total[level]
    #         correct = self.level_correct[level]
    #         acc = correct / total if total > 0 else 0
    #         print(f"  {level:>4}    {correct:>8}    {total:>8}    {acc:>10.4f}")
    #     leaf_acc = self.level_correct['leaf']/self.level_total['leaf'] if self.level_total['leaf'] > 0 else 0
    #     print(f"  {'Leaf'}    {self.level_correct['leaf']:>8}    {self.level_total['leaf']:>8}    {leaf_acc:>10.4f}")
    # def postprocess(self, preds):
    #     preds = super().postprocess(preds)
    #     filtered_preds = []
    #     for pred in preds:
    #         #print(pred)
    #         if pred is None or not len(pred['cls']):
    #             filtered_preds.append(pred)
    #             continue
            
    #         # Split into leaf and parent detections
    #         leaf_mask = pred['cls'] < self.leaf_nodes
    #         leaf_pred = {k: v[leaf_mask] for k, v in pred.items()}
    #         parent_pred = {k: v[~leaf_mask] for k, v in pred.items()}
            
    #         if not len(leaf_pred['cls']):
    #             filtered_preds.append(leaf_pred)
    #             continue
            
    #         n_leaf = len(leaf_pred['cls'])
    #         combined_scores = leaf_pred['conf'].clone().float()
            
    #         # Re-score using parent detections that overlap each leaf box
    #         if len(parent_pred['cls']):
    #             iou_matrix = box_iou(leaf_pred['bboxes'], parent_pred['bboxes'])
    #             parent_cls_id = parent_pred['cls'].long()
    #             parent_confs = parent_pred['conf'].float()
    #             ancestor_matrix = self.ancestor_matrix.to(combined_scores.device)
    #             for i in range(n_leaf):
    #                 leaf_cls = int(leaf_pred['cls'][i].item())
    #                 ancestor_vector = ancestor_matrix[leaf_cls]
    #                 overlap_mask = iou_matrix[i] > 0.3
                    
    #                 if not overlap_mask.any():
    #                     continue
    #                 overlapping_cls = parent_cls_id[overlap_mask]
    #                 overlapping_conf = parent_confs[overlap_mask]
                    
    #                 # Keep only parent detections that are true ancestors of the leaf class
    #                 is_ancestor = ancestor_vector[overlapping_cls] > 0
    #                 if is_ancestor.any():
    #                     parent_score = overlapping_conf[is_ancestor].mean().item()
    #                     combined_scores[i] = leaf_pred['conf'][i] * (1.0 + parent_score)
            
    #         # Re-rank top-5 leaf candidates by combined score; best-supported prediction is index 0
    #         top5_idx = combined_scores.argsort(descending=True)[:min(5, n_leaf)]
    #         final_pred = {k: v[top5_idx] for k, v in leaf_pred.items()}
    #         final_pred['conf'] = combined_scores[top5_idx]
    #         filtered_preds.append(final_pred)
        
    #     return filtered_preds
    

def get_hierarchical_validator(trainer):
    """
    Create a hierarchical validator for the trainer.

    Usage in training script:
        from hierarchical_validator import get_hierarchical_validator

        def on_train_start(trainer):
            # ... your existing code ...

            # Replace validator
            trainer.validator = get_hierarchical_validator(trainer)
    """
    args=copy(trainer.args)
    #args.conf = 0.5
    
    validator = FoodHierarchyDetectionValidator(
        hierarchy_path=conf.hierarchy_path,
        num_nodes=conf.num_nodes,
        leaf_nodes=conf.leaf_nodes,
        dataloader=trainer.test_loader,
        save_dir=trainer.save_dir,
        args=args,
        _callbacks=trainer.callbacks,
    )
    
    return validator

if __name__ == "__main__":
    val = FoodHierarchyDetectionValidator(
        hierarchy_path=conf.hierarchy_path,
        num_nodes=conf.num_nodes,
        leaf_nodes=conf.leaf_nodes,
        device=conf.device)
    
    preds = torch.load('preds.pt', weights_only=False)
    batch = torch.load('batch.pt', weights_only=False)
    print(len(preds))
    print(batch.keys())
    val._update_level_metrics(preds, batch)
    
    depth_map, leaf_to_ancestor, max_depth, level_to_nodes, level_to_parent_nodes = val._build_level_maps()
    #print("max_depth: ", max_depth)
    #print("depth_map: ", depth_map)
    #print("leaf_to_ancestor: ", leaf_to_ancestor)
    
    for level in range(max_depth + 1):
        nodes = level_to_nodes[level]
        leaves = [n for n in nodes if n < 63]
        parents = [n for n in nodes if n >= 63]
        print(f"Level {level:2d}: {len(parents):3d} parent nodes, {len(leaves):3d} leaf nodes")
    
    # import sys
    # from ultralytics import YOLO
    # import config as conf
    
    # model_path = sys.argv[1]
    # model = YOLO(model_path)
    # model.task_map["detect"]["validator"] = FoodHierarchyDetectionValidator
    
    # metrics = model.val(
    #     data=conf.data_path,
    #     imgsz=conf.imgsz,
    #     batch=conf.batch,
    #     conf=0.25,
    #     iou=0.7,
    #     device=conf.device,
    #     split="val",
    #     plots=True
    # )
    
    # box = metrics.box
    # print("\n=== Validation results (leaf classes only) ===")
    # print(f"mAP50         : {box.map50:.4f}")
    # print(f"mAP50-95      : {box.map:.4f}")
    # print(f"Precision     : {box.mp:.4f}")
    # print(f"Recall        : {box.mr:.4f}")

    # print("\nPer-class mAP50:")
    # for i, (ap50, ap) in enumerate(zip(box.ap50, box.ap)):
    #     print(f"  [{i:3d}] ap50={ap50:.3f}  ap={ap:.3f}")