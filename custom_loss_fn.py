import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Any
from collections import deque
from ultralytics.utils.loss import v8DetectionLoss, FocalLoss
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.ops import xywh2xyxy

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg # strong downweight for easy negatives
        self.gamma_pos = gamma_pos # no downweight for positive class (preserve recall)
        self.clip = clip # shift negatives down by this margin
    
    def forward(self, preds, targets):
        if torch.isnan(preds).any():
            print("preds has Nan")
        pred_sigmoid = preds.sigmoid()
        if torch.isnan(pred_sigmoid).any():
            print("pred_sigmoid has Nan")
        # Shift: reduce effective negative probability (hardens negative mining)
        pred_sigmoid_neg = (pred_sigmoid - self.clip).clamp(min=0)
        if torch.isnan(pred_sigmoid_neg).any():
            print("pred_sigmoid_neg has Nan")
        # BCE for pos and neg separately
        loss_pos_raw = -targets * F.logsigmoid(preds)
        if torch.isnan(loss_pos_raw).any():
            print("loss_pos_raw has Nan")
        loss_neg_raw = -(1 - targets) * torch.log((1 - pred_sigmoid_neg))
        if torch.isnan(loss_neg_raw).any():
            print("loss_neg_raw has Nan")
        
        # Asymmetric focusing
        focal_pos = (1 - pred_sigmoid) ** self.gamma_pos
        if torch.isnan(focal_pos).any():
            print("focal_pos has Nan")
        focal_neg = pred_sigmoid_neg ** self.gamma_neg
        if torch.isnan(focal_neg).any():
            print("focal_neg has Nan")
        total_focal_loss = focal_pos * loss_pos_raw + focal_neg * loss_neg_raw
        #print("total_focal_loss: ", total_focal_loss.mean(2).sum())
        return total_focal_loss.mean(2).sum()  # reduce outside


# loss = AsymmetricLoss()
# p = torch.randn(size=(16, 8400, 125))
# t = torch.randn(size=(16, 8400, 125))
# loss(p ,t)



class FoodCurriculumLoss(nn.Module):
    def __init__(self, hierarchy_path, num_nodes, leaf_nodes, device='cpu', alpha=0.2):
        super(FoodCurriculumLoss, self).__init__()
        self.hierarchy = torch.load(hierarchy_path)
        self.parent_map = self.hierarchy["parent_map"]
        self.ancestor_matrix = self.hierarchy["ancestor_matrix"].to(device)
        self.num_nodes = num_nodes
        self.leaf_nodes = leaf_nodes
        self.device = device
        self.alpha = alpha
        self.sibling_matrix = self._compute_sibling_matrix().to(device)
        self.register_buffer("child_ids", torch.tensor(list(self.parent_map.keys()), dtype=torch.long))
        self.register_buffer("parent_ids", torch.tensor(list(self.parent_map.values()), dtype=torch.long))
        leaf_pos_weight = torch.ones(self.num_nodes)
        leaf_pos_weight[:self.leaf_nodes] = 2.0
        self.bce_loss = nn.BCEWithLogitsLoss(reduction="none", pos_weight=leaf_pos_weight.to(device))
        self.asymp_loss = AsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0)
        
        # Compute depth once - used by curriculum scheduler
        self.depth = self._compute_depth()
        self.max_depth = int(self.depth.max().item())
        num_phases = self.max_depth + 1
        
        # Start with only root-level nodes active
        self.register_buffer("class_weights", (self.depth == 0).float())
        
        print(f"[CurriculumLoss] max_depth={self.max_depth} -> {num_phases} training phases")
        dist = [(int(d), int((self.depth == d).sum())) for d in range(num_phases)]
        print(f"[CurriculumLoss] nodes per depth level: {dist}")
    
    def _compute_sibling_matrix(self):
        parent_ids = torch.full((self.num_nodes,), -1, dtype=torch.long)
        for child, parent in self.parent_map.items():
            parent_ids[child] = parent
        same_parent = (parent_ids.unsqueeze(1) == parent_ids.unsqueeze(0))
        sibling_matrix = same_parent.float()
        sibling_matrix.fill_diagonal_(0.0) # exclude self
        return sibling_matrix
    
    def get_hierarchy_aware_soft_negative_targets(self, targets):
        labels = torch.argmax(targets, dim=2)
        soft_scores = targets.max(dim=2).values
        hier_targets = self.ancestor_matrix[labels].float()
        hier_targets[:, :, :self.leaf_nodes] *= soft_scores.unsqueeze(-1)
        
        # Soft negatives - sibling classes get a small signal - not a hard 0
        soft_negative_weight = 0.05
        soft_negatives = self.sibling_matrix[labels] * soft_negative_weight
        hier_targets = torch.max(hier_targets, soft_negatives)
        fg_mask = targets.sum(dim=2) > 0
        hier_targets = hier_targets * fg_mask.unsqueeze(-1)
        return hier_targets
    
    def _compute_depth(self):
        children = {i: [] for i in range(self.num_nodes)}
        for child, parent in self.parent_map.items():
            children[parent].append(child)
        all_children = set(self.parent_map.keys())
        root = next(i for i in range(self.num_nodes) if i not in all_children)
        depth = torch.zeros(self.num_nodes, dtype=torch.float)
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for child in children[node]:
                depth[child] = depth[node] + 1
                queue.append(child)
        return depth
    
    def get_cb_weights(self, samples_per_class: list, beta=0.999):
        """
        samples_per_class: list of sample counts for each leaf class (length = leaf_nodes)
        beta: smoothing factor (0.9 to 0.9999)
        """
        effective_num = [(1 - beta ** n) / (1 - beta) for n in samples_per_class]
        weights = [1.0 / e for e in effective_num]
        weights = torch.tensor(weights, dtype=torch.float)
        weights = weights / weights.sum() * len(weights)   # normalise
        # Pad internal nodes with 1.0
        full_weights = torch.ones(self.num_nodes)
        full_weights[:self.leaf_nodes] = weights
        return full_weights

    
    def update_epoch(self, current_epoch: int, total_epochs: int):
        """
        Phase-based curriculum: unlock one hierarchy level per phase
        
        With max_depth=3 and 100 epochs -> 4 phases of 25 epoch each:
            phase 0 (ep 0-24): Only root active
            phase 1 (ep 25-49): depth 0, 1 active
            phase 2 (ep 50-74): depth 0, 1, 2 active
            phase 3 (ep 75-99): all nodes including leaves active
        """
        min_leaf_weight = 0.1    # leaves always get at least 10% signal
        num_phases = self.max_depth + 1
        progress = current_epoch / max(total_epochs - 1, 1)
        phase_float = progress * num_phases
        current_level = min(int(phase_float), self.max_depth)
        phase_progress = phase_float - int(phase_float)
        
        weights = torch.zeros(self.num_nodes, device=self.device)
        weights[self.depth <= current_level] = 1.0
        if current_level < self.max_depth:
            weights[self.depth == current_level + 1] = phase_progress
        
        # Never fully suppress leaf nodes
        leaf_mask = self.depth == self.max_depth
        weights[leaf_mask] = torch.clamp(weights[leaf_mask], min=min_leaf_weight)
        
        self.class_weights = weights
        
        if current_epoch % 5 == 0:
            active = int((weights > 0).sum())
            print(f"[CurriculumLoss] epoch {current_epoch}/{total_epochs} | "
                  f"level={current_level}/{self.max_depth} | "
                  f"next_level_blend={phase_progress:.2f} | "
                  f"active_nodes={active}/{self.num_nodes}")
    
    def get_hierarchical_targets(self, targets):
        labels = torch.argmax(targets, dim=2)
        soft_scores = targets.max(dim=2).values
        hier_targets = self.ancestor_matrix[labels].float()
        hier_targets[:, :, :self.leaf_nodes] *= soft_scores.unsqueeze(-1)
        fg_mask = targets.sum(dim=2) > 0
        hier_targets = hier_targets * fg_mask.unsqueeze(-1)
        return hier_targets

    def hierarchical_consistency_loss(self, preds):
        probs = torch.sigmoid(preds)
        child_probs = probs[:, :, self.child_ids]
        parent_probs = probs[:, :, self.parent_ids]
        loss = torch.relu(child_probs - parent_probs)
        return loss.sum()
    
    def curriculum_loss(self, preds, targets):
        loss = self.bce_loss(preds, targets)
        gamma = 1.5
        pred_prob = preds.sigmoid()
        p_t = targets * pred_prob + (1 - targets) * (1 - pred_prob)
        loss = loss * (1.0 - p_t) ** gamma
        # Zero-out inactive levels via curriculum weights
        loss = loss * self.class_weights.to(loss.device)
        return loss.sum()
    
    def forward(self, preds, targets):
        #hier_targets = self.get_hierarchical_targets(targets).to(self.device)
        hier_targets = self.get_hierarchy_aware_soft_negative_targets(targets).to(self.device)
        #cls_loss = self.curriculum_loss(preds, hier_targets)
        cls_loss = self.asymp_loss(preds, hier_targets)
        #print("cls_loss: ", cls_loss)
        consistency_loss = self.hierarchical_consistency_loss(preds)
        return cls_loss + self.alpha * consistency_loss


class FoodHierarchicalLoss(nn.Module):
    def __init__(self, hierarchy_path, num_nodes, leaf_nodes, device='cpu',
                 alpha_schedule='fixed', alpha_min=0.0, alpha_max=0.5):
        super(FoodHierarchicalLoss, self).__init__()
        self.hierarchy = torch.load(hierarchy_path)
        self.parent_map = self.hierarchy["parent_map"]
        self.ancestor_matrix = self.hierarchy["ancestor_matrix"].to(device)
        self.register_buffer("child_ids", torch.tensor(list(self.parent_map.keys()), dtype=torch.long))
        self.register_buffer("parent_ids", torch.tensor(list(self.parent_map.values()), dtype=torch.long))
        self.num_nodes = num_nodes
        self.leaf_nodes = leaf_nodes
        self.device = device
        self.alpha = alpha_min
        self.alpha_schedule = alpha_schedule   # 'fixed', 'linear', 'cosine'
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        leaf_pos_weight = torch.ones(self.num_nodes)
        leaf_pos_weight[:self.leaf_nodes] = 2.0
        self.bce_loss = nn.BCEWithLogitsLoss(reduction="none", pos_weight=leaf_pos_weight.to(device))
        #self.bce_loss = FocalLoss(gamma=2.0, alpha=0.5)
        self.register_buffer("class_weights", self.get_hierarchical_weights())
        print("ancestor shape: ", self.ancestor_matrix.shape)
    
    def update_alpha(self, current_epoch: int, total_epochs: int):
        if self.alpha_schedule == 'fixed':
            return
        elif self.alpha_schedule == 'linear':
            self.alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * (current_epoch / max(total_epochs - 1, 1))
        elif self.alpha_schedule == 'cosine':
            cosine_progress = 0.5 * (1 + torch.cos(torch.tensor(current_epoch / max(total_epochs - 1, 1) * np.pi)))
            self.alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * cosine_progress.item()
        else:
            raise ValueError(f"Invalid alpha_schedule: {self.alpha_schedule}")
        
        if current_epoch % 10 == 0:
            print(f"[HierLoss] epoch {current_epoch}/{total_epochs} | alpha={self.alpha:.4f}")
    
    def hierarchical_consistency_loss(self, preds, fg_mask):
        probs = torch.sigmoid(preds[fg_mask])    # Only foreground anchors
        child_probs = probs[:, self.child_ids]
        parent_probs = probs[:, self.parent_ids]
        loss = torch.relu(child_probs - parent_probs)
        return loss.sum()
    
    def get_hierarchical_weights(self):
        # This function computes depth-based weights for all classes - deeper nodes get higher weight, 
        # shallower nodes get lower weights 
        children = {i: [] for i in range(self.num_nodes)}
        for child, parent in self.parent_map.items():
            children[parent].append(child)
        
        all_children = set(self.parent_map.keys())
        root = next(i for i in range(self.num_nodes) if i not in all_children)
        
        depth = torch.zeros(self.num_nodes, dtype=torch.float)
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for child in children[node]:
                depth[child] = depth[node] + 1
                queue.append(child)
        
        max_depth = depth.max()
        #weights = (max_depth - depth + 1.0) / (max_depth + 1.0)
        weights = (depth + 1.0) / (max_depth + 1.0)    # deeper = higher weights
        return weights.clamp(min=0.5)
    
    def get_hierarchical_targets(self, targets):
        # This function returns per class hierarchical targets. Parent node will get hard 1.0,
        # child node will get soft scores as target
        #print("targets shape: ", targets.shape)
        labels = torch.argmax(targets, dim=2)
        #print(labels.shape)
        soft_scores = targets.max(dim=2).values    # How confident the target class is
        
        hier_targets = self.ancestor_matrix[labels].float()
        #hier_targets = hier_targets * soft_scores.unsqueeze(-1)    # Uniform soft labeling
        hier_targets[:, :, :self.leaf_nodes] *= soft_scores.unsqueeze(-1)
        
        fg_mask = targets.sum(dim=2) > 0
        hier_targets = hier_targets * fg_mask.unsqueeze(-1)
        return hier_targets, fg_mask
    
    def hierarchical_bce_loss(self, preds, targets):
        loss = self.bce_loss(preds, targets)
        loss = loss * self.class_weights.to(loss.device)
        return loss.sum()
    
    def hierarchical_focal_loss(self, preds, targets):
        loss = self.bce_loss(preds, targets)
        gamma = 1.5
        pred_prob = preds.sigmoid()
        p_t = targets * pred_prob + (1 - targets) * (1 - pred_prob)
        loss = loss * (1.0 - p_t) ** gamma
        
        loss = loss * self.class_weights.to(loss.device)
        return loss.sum()
    
    def forward(self, preds, targets):
        hier_targets, fg_mask = self.get_hierarchical_targets(targets)
        hier_targets = hier_targets.to(self.device)
        bce_loss = self.hierarchical_bce_loss(preds, hier_targets)
        #bce_loss = self.hierarchical_focal_loss(preds, hier_targets)
        consistency_loss = self.hierarchical_consistency_loss(preds, fg_mask)
        loss = (1 - self.alpha) * bce_loss + self.alpha * consistency_loss
        return loss
        
 
class FoodCurriculumLossV2(nn.Module):
    def __init__(self, hierarchy_path, num_nodes, leaf_nodes, device='cpu', alpha_schedule='fixed',
                    alpha_min=0.0, alpha_max=0.8, start_level=2):
        super(FoodCurriculumLossV2, self).__init__()
        self.hierarchy = torch.load(hierarchy_path)
        self.parent_map = self.hierarchy["parent_map"]
        self.ancestor_matrix = self.hierarchy["ancestor_matrix"].to(device)
        self.start_level = start_level
        self.num_nodes = num_nodes
        self.leaf_nodes = leaf_nodes
        self.device = device
        self.alpha = alpha_min
        self.alpha_schedule = alpha_schedule
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.depth = self._compute_depth()
        self.max_depth = int(self.depth.max().item())
        self.register_buffer("class_weights", self._compute_weights())
        self.register_buffer("active_mask", (self.depth <= self.start_level).float())
        self.register_buffer("child_ids", torch.tensor(list(self.parent_map.keys()), dtype=torch.long))
        self.register_buffer("parent_ids", torch.tensor(list(self.parent_map.values()), dtype=torch.long))
        leaf_pos_weight = torch.ones(self.num_nodes)
        leaf_pos_weight[:self.leaf_nodes] = 2.0
        self.bce_loss = nn.BCEWithLogitsLoss(reduction="none", pos_weight=leaf_pos_weight.to(device))
    
    def update_alpha(self, current_epoch: int, total_epochs: int):
        if self.alpha_schedule == 'fixed':
            return
        elif self.alpha_schedule == 'linear':
            self.alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * (current_epoch / max(total_epochs - 1, 1))
        elif self.alpha_schedule == 'cosine':
            cosine_progress = 0.5 * (1 + torch.cos(torch.tensor(current_epoch / max(total_epochs - 1, 1) * np.pi)))
            self.alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * cosine_progress.item()
        else:
            raise ValueError(f"Invalid alpha_schedule: {self.alpha_schedule}")
        
        if current_epoch % 10 == 0:
            print(f"[HierLoss] epoch {current_epoch}/{total_epochs} | alpha={self.alpha:.4f}")
            
    def _compute_depth(self):
        children = {i: [] for i in range(self.num_nodes)}
        for child, parent in self.parent_map.items():
            children[parent].append(child)
        all_children = set(self.parent_map.keys())
        root = next(i for i in range(self.num_nodes) if i not in all_children)
        depth = torch.zeros(self.num_nodes, dtype=torch.float)
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for child in children[node]:
                depth[child] = depth[node] + 1
                queue.append(child)
        return depth
    
    def _compute_weights(self):
        weights = (self.depth + 1.0) / (self.depth.max() + 1.0)
        return weights.clamp(min=0.5)
    
    def get_hierarchical_targets(self, targets):
        # This function returns per class hierarchical targets. Parent node will get hard 1.0,
        # child node will get soft scores as target
        #print("targets shape: ", targets.shape)
        labels = torch.argmax(targets, dim=2)
        #print(labels.shape)
        soft_scores = targets.max(dim=2).values    # How confident the target class is
        
        hier_targets = self.ancestor_matrix[labels].float()
        hier_targets = hier_targets * soft_scores.unsqueeze(-1)    # Uniform soft labeling
        #hier_targets[:, :, :self.leaf_nodes] *= soft_scores.unsqueeze(-1)
        
        fg_mask = targets.sum(dim=2) > 0
        hier_targets = hier_targets * fg_mask.unsqueeze(-1)
        return hier_targets, fg_mask
    
    def update_epoch(self, current_epoch: int, total_epochs: int):
        num_phases = self.max_depth - self.start_level + 1
        phase_len = max(total_epochs // num_phases, 1)
        current_phase = min(current_epoch // phase_len, num_phases - 1)
        
        max_active = self.start_level + current_phase
        mask = torch.zeros(self.num_nodes, device=self.device)
        print("Activating levels up to: ", max_active)
        for lvl in range(0, max_active + 1):
            mask = (self.depth == lvl).float().to(self.device) + mask
        # for lvl in range(self.start_level, max_active + 1):
        #     mask[self.depth == lvl] = 1.0
        mask[:63] = 1.0    # Always keep leaf nodes active
        self.active_mask = mask
    
    def hierarchical_bce_loss(self, preds, targets):
        loss = self.bce_loss(preds, targets)
        effective = self.class_weights.to(loss.device) * self.active_mask.to(loss.device)
        loss = loss * effective
        return loss.sum()
    
    def hierarchical_consistency_loss(self, preds, fg_mask):
        if not fg_mask.any():
            return torch.tensor(0.0, device=preds.device)
        probs = torch.sigmoid(preds[fg_mask])    # Only foreground anchors
        child_probs = probs[:, self.child_ids]
        parent_probs = probs[:, self.parent_ids]
        loss = torch.relu(child_probs - parent_probs)
        return loss.sum()
    
    def forward(self, preds, targets):
        hier_targets, fg_mask = self.get_hierarchical_targets(targets)
        hier_targets = hier_targets.to(self.device)
        bce_loss = self.hierarchical_bce_loss(preds, hier_targets)
        consistency_loss = self.hierarchical_consistency_loss(preds, fg_mask)
        loss = bce_loss + self.alpha * consistency_loss
        return loss

class V8HierarchicalDetectionLoss(v8DetectionLoss):
    def __init__(
        self,
        model,
        device,
        hierarchy_path=None,
        num_nodes=None,
        leaf_nodes=None,
        alpha=0.2,
        tal_topk=10,
        tal_topk2=None
    ):
        # Initialize parent class
        super().__init__(model, tal_topk, tal_topk2)
        self.device = device
        # Initialize hierarchical classification loss
        if hierarchy_path is not None:
            print(f"Loading hierarchy from: {hierarchy_path}")
            hierarchy_data = torch.load(hierarchy_path)

            # Assuming hierarchy.pt contains a linkage matrix
            if isinstance(hierarchy_data, dict):
                linkage_matrix = hierarchy_data.get('linkage_matrix', hierarchy_data.get('linkage'))
            else:
                linkage_matrix = hierarchy_data

            # Convert to numpy if needed
            if isinstance(linkage_matrix, torch.Tensor):
                linkage_matrix = linkage_matrix.cpu().numpy()

            # self.hierarchical_cls_loss = FoodHierarchicalLoss(
            #     hierarchy_path=hierarchy_path,
            #     num_nodes=num_nodes,
            #     leaf_nodes=leaf_nodes,
            #     device=self.device,
            #     alpha=alpha,
            #     alpha_schedule='cosine',
            #     alpha_min=0.1,
            #     alpha_max=0.5
            # )
            # self.hierarchical_cls_loss = FoodCurriculumLoss(
            #     hierarchy_path=hierarchy_path,
            #     num_nodes=num_nodes,
            #     leaf_nodes=leaf_nodes,
            #     device=self.device,
            #     alpha=alpha
            # )
            self.hierarchical_cls_loss = FoodCurriculumLossV2(
                hierarchy_path=hierarchy_path,
                num_nodes=num_nodes,
                leaf_nodes=leaf_nodes,
                device=self.device,
                alpha_schedule='cosine',
                alpha_min=0.1,
                alpha_max=0.5,
                start_level=1
            )
            self.use_hierarchical = True
            print(f"Hierarchical loss initialized with alpha={alpha}, num_classes={self.nc}")
        else:
            self.use_hierarchical = False
            print("Warning: No hierarchy_path provided, using standard BCE loss")
    
    def get_assigned_targets_and_loss(
        self,
        preds: dict[str, torch.Tensor],
        batch: dict[str, Any]
    ) -> tuple:
        """
        Override parent method to use hierarchical classification loss.

        This method computes box, cls, and dfl losses. We replace the
        classification loss computation with our hierarchical version.
        """
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)
        
        if self.use_hierarchical:
            #print("Running hierarchical loss")
            #torch.save(pred_scores, 'pred_scores.pt')
            #torch.save(target_scores, 'target_scores.pt')
            hier_loss = self.hierarchical_cls_loss(pred_scores, target_scores)
            loss[1] = hier_loss / target_scores_sum
        else:
            # Standard BCE loss (original implementation)
            loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum
        
        # Bbox loss (unchanged)
        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            loss.detach(),
        )  # loss(box, cls, dfl)

    def update_epoch(self, current_epoch: int, total_epochs: int):
        if self.use_hierarchical and hasattr(self.hierarchical_cls_loss, 'update_epoch'):
            self.hierarchical_cls_loss.update_epoch(current_epoch, total_epochs)
    
    
# Factory function to create the loss
def build_hierarchical_loss(model, hierarchy_path=None, alpha=0.2, tal_topk=10, tal_topk2=None):
    """
    Factory function to build hierarchical detection loss.

    Args:
        model: YOLO model instance
        hierarchy_path: Path to hierarchy.pt file
        alpha: Hierarchical loss weight
        tal_topk: Task-aligned assigner top-k
        tal_topk2: Task-aligned assigner secondary top-k

    Returns:
        v8HierarchicalDetectionLoss instance
    """
    return V8HierarchicalDetectionLoss(
        model=model,
        hierarchy_path=hierarchy_path,
        alpha=alpha,
        tal_topk=tal_topk,
        tal_topk2=tal_topk2
    )

#c = FoodCurriculumLoss("/home/soumen/RASOI_v2/hierarchy.pt", 125, 63)
#c._compute_sibling_matrix()

import config as conf
# food_loss = FoodHierarchicalLoss(
#                 hierarchy_path=conf.hierarchy_path,
#                 num_nodes=conf.num_nodes,
#                 leaf_nodes=conf.leaf_nodes,
#                 device=conf.device,
#                 alpha=0.2
#             )

# pred = torch.load('pred_scores.pt', weights_only=False)
# target = torch.load('target_scores.pt', weights_only=False)
# loss = food_loss.get_hierarchical_targets(target)

# print(food_loss.ancestor_matrix[50][50])

# loss_fn = FoodCurriculumLossV2(
#                 hierarchy_path=conf.hierarchy_path,
#                 num_nodes=conf.num_nodes,
#                 leaf_nodes=conf.leaf_nodes,
#                 device=conf.device,
#                 alpha=0.2,
#                 start_level=1
#                 )

# d = loss_fn._compute_depth()
# #print(d)
# c = (d <= 12).sum()
# #print(c)
# #print(loss_fn.max_depth)
# #loss_fn.update_epoch(current_epoch=90, total_epochs=100)
# # print(loss_fn.active_mask)
# # print(loss_fn.active_mask.sum())

# target = torch.load('target_scores.pt', weights_only=False)
# hier_targets, fg_mask = loss_fn.get_hierarchical_targets(target)

# fg_indices = fg_mask.nonzero(as_tuple=False)
# #print("Foreground indices: ", fg_indices)
# # if len(fg_indices):
# #     b, a = fg_indices[1]
# #     gt_cls = target[b, a].argmax().item()
# #     print(f"\nSample foreground anchor - GT class: {gt_cls}")
# #     print("\nLeaf targets (0-62): ", hier_targets[b, a, :loss_fn.leaf_nodes].tolist())
# #     print("\nParent targets (63-124): ", hier_targets[b, a, loss_fn.leaf_nodes:].tolist())
# #     print("\nActive mask for this sample: ", loss_fn.active_mask.tolist())

# print(loss_fn.parent_map)