import math
from collections import defaultdict

import torch
from torch import nn


def _edge_parent_child(edge):
    if len(edge) < 2:
        raise ValueError("Each edge must contain at least parent and child nodes.")
    return int(edge[0]), int(edge[1])


def _children_by_parent(edge_list):
    children = defaultdict(list)
    child_to_parent = {}
    for edge in edge_list:
        parent, child = _edge_parent_child(edge)
        if child in child_to_parent and child_to_parent[child] != parent:
            raise ValueError(f"Node {child} has multiple parents.")
        child_to_parent[child] = parent
        children[parent].append(child)

    return {parent: tuple(sorted(child_nodes)) for parent, child_nodes in children.items()}


def leaf_paths(edge_list, root_node):
    """Return root-to-leaf node paths for the tree reachable from ``root_node``."""
    root_node = int(root_node)
    children = _children_by_parent(edge_list)
    paths = {}

    def visit(node, path, visiting):
        if node in visiting:
            raise ValueError("edge_list must describe an acyclic tree.")
        if node not in children:
            paths[node] = tuple(path)
            return

        visiting.add(node)
        for child in children[node]:
            visit(child, [*path, child], visiting)
        visiting.remove(node)

    visit(root_node, [root_node], set())
    return paths


def sibling_groups(edge_list, root_node):
    """Return reachable sibling groups as ``parent_node -> child_nodes``."""
    root_node = int(root_node)
    children = _children_by_parent(edge_list)
    groups = {}
    stack = [root_node]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen:
            raise ValueError("edge_list must describe an acyclic tree.")
        seen.add(node)
        if node in children:
            groups[node] = children[node]
            stack.extend(children[node])
    return groups


class HierarchicalCrossEntropyLoss(nn.Module):
    """Bertinetto-style hierarchical cross entropy over leaf logits.

    Input channels are leaf-class logits. For each target leaf, the loss sums
    ``-log P(true_child | parent)`` over the root-to-leaf path. The default
    ``edge_weight_mode="depth"`` uses ``alpha ** depth`` weights, where depth is
    zero for root edges. Passing ``edge_weights`` uses explicit ``(parent, child)``
    weights instead.
    """

    def __init__(
        self,
        edge_list,
        root_node,
        id_classes=None,
        edge_weight_mode="depth",
        alpha=0.5,
        edge_weights=None,
        ignore_label=None,
        eps=1e-6,
        reduction="mean",
    ):
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be one of 'mean', 'sum', or 'none'.")
        if eps <= 0:
            raise ValueError("eps must be positive.")
        if edge_weights is not None:
            edge_weight_mode = "explicit"
        if edge_weight_mode not in {"depth", "explicit"}:
            raise ValueError("edge_weight_mode must be 'depth' or 'explicit'.")
        if edge_weight_mode == "explicit" and edge_weights is None:
            raise ValueError("edge_weights is required when edge_weight_mode='explicit'.")

        self.edge_list = [tuple(edge) for edge in edge_list]
        self.root_node = int(root_node)
        self.edge_weight_mode = edge_weight_mode
        self.alpha = float(alpha)
        self.ignore_label = None if ignore_label is None else int(ignore_label)
        self.eps = float(eps)
        self.reduction = reduction

        self.paths = leaf_paths(self.edge_list, self.root_node)
        self.groups = sibling_groups(self.edge_list, self.root_node)
        self.leaf_nodes = sorted(self.paths)
        self.id_classes = (
            list(self.leaf_nodes)
            if id_classes is None
            else [int(class_id) for class_id in id_classes]
        )
        self._validate_class_order()

        explicit_weights = None
        if edge_weights is not None:
            explicit_weights = {
                (int(parent), int(child)): float(weight)
                for (parent, child), weight in edge_weights.items()
            }
        self._edge_weights = explicit_weights

        self._path_edges = {
            leaf: tuple(zip(path[:-1], path[1:]))
            for leaf, path in self.paths.items()
        }
        self._descendant_leaves = {
            node: frozenset(
                leaf for leaf, path in self.paths.items()
                if node in path
            )
            for path in self.paths.values()
            for node in path
        }
        self._leaf_to_channel = {
            class_id: channel for channel, class_id in enumerate(self.id_classes)
        }
        self._descendant_masks = {
            node: self._make_descendant_mask(node)
            for node in self._descendant_leaves
        }
        self._check_explicit_weights()

        self.register_buffer("_class_to_index", self._prepare_class_index())

    def _validate_class_order(self):
        if len(self.id_classes) == 0:
            raise ValueError("at least one leaf class is required.")
        if len(set(self.id_classes)) != len(self.id_classes):
            raise ValueError("id_classes must not contain duplicates.")
        if set(self.id_classes) != set(self.leaf_nodes):
            raise ValueError("id_classes must contain exactly the reachable leaf nodes.")
        if any(class_id < 0 for class_id in self.id_classes):
            raise ValueError("id_classes must contain non-negative integer class ids.")

    def _prepare_class_index(self):
        mapping = torch.full((max(self.id_classes) + 1,), -1, dtype=torch.long)
        for index, class_id in enumerate(self.id_classes):
            mapping[class_id] = index
        return mapping

    def _make_descendant_mask(self, node):
        mask = torch.zeros(len(self.id_classes), dtype=torch.bool)
        for leaf in self._descendant_leaves[node]:
            mask[self._leaf_to_channel[leaf]] = True
        return mask

    def _check_explicit_weights(self):
        if self.edge_weight_mode != "explicit":
            return
        missing_edges = {
            edge
            for path_edges in self._path_edges.values()
            for edge in path_edges
            if edge not in self._edge_weights
        }
        if missing_edges:
            raise ValueError(f"edge_weights is missing weights for edges: {sorted(missing_edges)}")

    def _edge_weight(self, edge, depth, dtype, device):
        if self.edge_weight_mode == "explicit":
            value = self._edge_weights[edge]
        else:
            value = self.alpha ** depth
        return torch.as_tensor(value, dtype=dtype, device=device)

    def _flatten_target(self, target, batch_size, spatial_shape):
        if target.ndim == len(spatial_shape) + 2 and target.shape[1] == 1:
            target = target[:, 0]
        if target.shape != (batch_size, *spatial_shape):
            raise ValueError(
                "target must have shape (B, *spatial) or (B, 1, *spatial) matching input."
            )
        return target.reshape(batch_size, -1).long()

    def _target_to_channel_index(self, target, valid_mask):
        target_index = torch.full_like(target, -1)
        if not valid_mask.any():
            return target_index

        valid_target = target[valid_mask]
        mapping = self._class_to_index.to(device=target.device)
        if valid_target.min() < 0 or valid_target.max() >= mapping.shape[0]:
            raise ValueError("target contains class ids outside id_classes.")
        valid_index = mapping[valid_target]
        if (valid_index < 0).any():
            raise ValueError("target contains class ids outside id_classes.")
        target_index[valid_mask] = valid_index
        return target_index

    def forward(self, input, target):
        if input.ndim < 3:
            raise ValueError("input must have shape (B, C, *spatial).")

        batch_size, num_classes = input.shape[:2]
        spatial_shape = input.shape[2:]
        if num_classes != len(self.id_classes):
            raise ValueError("input channel count must match the number of leaf classes.")

        target = self._flatten_target(target, batch_size, spatial_shape).to(device=input.device)
        valid_mask = torch.ones_like(target, dtype=torch.bool)
        if self.ignore_label is not None:
            valid_mask = target != self.ignore_label
        target_index = self._target_to_channel_index(target, valid_mask)

        loss_dtype = torch.float32 if input.dtype in (torch.float16, torch.bfloat16) else input.dtype
        if not valid_mask.any():
            if self.reduction == "none":
                return input.to(dtype=loss_dtype).sum(dim=1) * 0.0
            return input.to(dtype=loss_dtype).sum() * 0.0

        logits_by_voxel = input.reshape(batch_size, num_classes, -1).permute(0, 2, 1)
        voxel_loss = input.new_zeros(batch_size, target.shape[1], dtype=loss_dtype)
        log_eps = math.log(self.eps)

        for channel, leaf in enumerate(self.id_classes):
            class_mask = valid_mask & (target_index == channel)
            if not class_mask.any():
                continue
            class_logits = logits_by_voxel[class_mask].to(dtype=loss_dtype)
            class_loss = class_logits.new_zeros(class_logits.shape[0], dtype=loss_dtype)
            for depth, edge in enumerate(self._path_edges[leaf]):
                parent, child = edge
                parent_mask = self._descendant_masks[parent].to(device=input.device)
                child_mask = self._descendant_masks[child].to(device=input.device)
                child_log_mass = torch.logsumexp(class_logits[:, child_mask], dim=1)
                parent_log_mass = torch.logsumexp(class_logits[:, parent_mask], dim=1)
                log_conditional = child_log_mass - parent_log_mass
                edge_loss = -torch.logaddexp(
                    log_conditional,
                    log_conditional.new_full((), log_eps),
                )
                class_loss = class_loss + self._edge_weight(edge, depth, loss_dtype, input.device) * edge_loss.to(
                    dtype=loss_dtype
                )
            voxel_loss[class_mask] = class_loss

        if self.reduction == "none":
            return voxel_loss.reshape(batch_size, *spatial_shape)
        if self.reduction == "sum":
            return voxel_loss[valid_mask].sum()
        return voxel_loss[valid_mask].mean()
