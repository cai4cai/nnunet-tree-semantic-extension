import torch

from torch.nn.modules.loss import _Loss

from nnunetv2.training.hierarchy.utils.utils import find_leaf_node, distance_between_leaves, assign_weight_to_level


class WassersteinBasedLoss(_Loss):
    def __init__(self, edges, root_node, device, id_classes=None, alpha=0.0, beta=1e-2,
                 base_loss=torch.nn.CrossEntropyLoss(reduction='mean')):
        super().__init__()

        self.base_loss = base_loss
        self.id_classes = id_classes
        self.edges = edges
        self.device = device
        self.M = self.compute_ground_distance_matrix(edges, root_node)
        self.M_sorted = self.compute_ground_distance_matrix(edges, root_node, sorted=True)
        self.alpha = alpha
        self.beta = beta

    def forward(self, prob1, prob2):
        base_loss = self.base_loss(prob1, prob2)
        zero_tensor = torch.zeros_like(prob2, dtype=prob1.dtype).expand(-1, prob1.shape[1], -1, -1, -1)
        prob2 = zero_tensor.clone().scatter_(1, prob2.long(), 1.0)
        wass_dist = self.wasserstein_distance(prob1.softmax(dim=1), prob2)
        return (self.alpha * base_loss + self.beta * wass_dist).mean()

    def compute_ground_distance_matrix(self, edges, root=1, sorted=False):
        N = len(find_leaf_node(edges))
        M = torch.zeros(N, N, device=self.device)

        for i, leaf1 in enumerate(find_leaf_node(edges)):
            for j, leaf2 in enumerate(find_leaf_node(edges)):
                if sorted:
                    M[i, j] = distance_between_leaves(edges, root, leaf1, leaf2)
                else:
                    M[leaf1, leaf2] = distance_between_leaves(edges, root, leaf1, leaf2)

        if self.id_classes is not None:
            return M[self.id_classes, :][:, self.id_classes]
        else:
            return M

    def wasserstein_distance(self, prob1, prob2):
        # print(self.ce_loss(prob1, prob2).shape)
        # assuming bg class index is 0... we need to remove the loss calculation using bg class
        temp = torch.einsum('cs,bcxyz->bsxyz', self.M[1:,1:], prob1[:, 1:, ...])
        # print(temp.flatten(), prob2.flatten())
        # print(temp.shape, prob2.shape)
        loss = torch.einsum('bsxyz,bsxyz->bxyz', temp, prob2[:, 1:, ...])

        return loss.mean()


class GeneralizedWassersteinDiceLoss(_Loss):
    """Fidon-style Generalized Wasserstein Dice Loss.

    By default class 0 is treated as background: its alpha weight is 0, while
    all foreground classes have alpha 1. Background voxels therefore contribute
    to the all-error term, but not to the generalized true-positive numerator.
    """

    def __init__(
        self,
        dist_matrix=None,
        edges=None,
        root_node=None,
        id_classes=None,
        background_class=0,
        alpha=None,
        smooth_nr=1e-5,
        smooth_dr=1e-5,
        reduction="mean",
        device=None,
    ):
        super().__init__()
        if (dist_matrix is None) == (edges is None):
            raise ValueError("Provide exactly one of dist_matrix or edges.")
        if edges is not None and root_node is None:
            raise ValueError("root_node is required when edges are provided.")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be one of 'mean', 'sum', or 'none'.")

        matrix, class_order = self._prepare_distance_matrix(
            dist_matrix=dist_matrix,
            edges=edges,
            root_node=root_node,
            id_classes=id_classes,
            device=device,
        )
        self._validate_distance_matrix(matrix)
        matrix = self._normalize_distance_matrix(matrix)

        self.id_classes = class_order
        self.background_class = background_class
        self.smooth_nr = smooth_nr
        self.smooth_dr = smooth_dr
        self.reduction = reduction

        self.register_buffer("M", matrix)
        self.register_buffer("alpha", self._prepare_alpha(alpha, class_order, background_class, matrix.device))
        self.register_buffer("_class_to_index", self._prepare_class_index(class_order, matrix.device))

    @staticmethod
    def _prepare_distance_matrix(dist_matrix, edges, root_node, id_classes, device):
        if dist_matrix is not None:
            matrix = torch.as_tensor(dist_matrix, dtype=torch.float32, device=device)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                raise ValueError("dist_matrix must be a square matrix.")
            class_order = (
                list(range(matrix.shape[0]))
                if id_classes is None
                else [int(class_id) for class_id in id_classes]
            )
            if len(class_order) != matrix.shape[0]:
                raise ValueError("id_classes length must match dist_matrix size.")
            return matrix, class_order

        class_order = (
            sorted(int(class_id) for class_id in find_leaf_node(edges))
            if id_classes is None
            else [int(class_id) for class_id in id_classes]
        )
        matrix = torch.zeros(len(class_order), len(class_order), dtype=torch.float32, device=device)
        for i, leaf1 in enumerate(class_order):
            for j, leaf2 in enumerate(class_order):
                matrix[i, j] = distance_between_leaves(edges, root_node, leaf1, leaf2)
        return matrix, class_order

    @staticmethod
    def _validate_distance_matrix(matrix):
        if not torch.isfinite(matrix).all():
            raise ValueError("distance matrix must contain only finite values.")
        if (matrix < 0).any():
            raise ValueError("distance matrix must not contain negative values.")
        diagonal = torch.diagonal(matrix)
        if not torch.allclose(diagonal, torch.zeros_like(diagonal)):
            raise ValueError("distance matrix diagonal must be zero.")

    @staticmethod
    def _normalize_distance_matrix(matrix):
        max_distance = matrix.max()
        if max_distance > 0:
            matrix = matrix / max_distance
        return matrix

    @staticmethod
    def _prepare_alpha(alpha, class_order, background_class, device):
        if alpha is None:
            alpha_tensor = torch.ones(len(class_order), dtype=torch.float32, device=device)
            if background_class in class_order:
                alpha_tensor[class_order.index(background_class)] = 0.0
            return alpha_tensor

        alpha_tensor = torch.as_tensor(alpha, dtype=torch.float32, device=device)
        if alpha_tensor.ndim != 1 or alpha_tensor.shape[0] != len(class_order):
            raise ValueError("alpha must be a 1D tensor/list with one value per class.")
        return alpha_tensor

    @staticmethod
    def _prepare_class_index(class_order, device):
        if len(class_order) == 0:
            raise ValueError("at least one class id is required.")
        if len(set(class_order)) != len(class_order):
            raise ValueError("id_classes must not contain duplicates.")
        if any(class_id < 0 for class_id in class_order):
            raise ValueError("id_classes must contain non-negative integer class ids.")
        mapping = torch.full((max(class_order) + 1,), -1, dtype=torch.long, device=device)
        for index, class_id in enumerate(class_order):
            mapping[class_id] = index
        return mapping

    def _flatten_target(self, target, batch_size, spatial_shape):
        if target.ndim == len(spatial_shape) + 2 and target.shape[1] == 1:
            target = target[:, 0]
        if target.shape != (batch_size, *spatial_shape):
            raise ValueError(
                "target must have shape (B, *spatial) or (B, 1, *spatial) matching input."
            )
        return target.reshape(batch_size, -1).long()

    def _target_to_matrix_index(self, target):
        mapping = self._class_to_index.to(device=target.device)
        if target.numel() == 0:
            return target
        if target.min() < 0 or target.max() >= mapping.shape[0]:
            raise ValueError("target contains class ids outside id_classes.")
        target_index = mapping[target]
        if (target_index < 0).any():
            raise ValueError("target contains class ids outside id_classes.")
        return target_index

    def forward(self, input, target):
        if input.ndim < 3:
            raise ValueError("input must have shape (B, C, *spatial).")

        batch_size, num_classes = input.shape[:2]
        spatial_shape = input.shape[2:]
        if num_classes != self.M.shape[0]:
            raise ValueError("input channel count must match the distance matrix size.")

        input_float = input.float()
        probs = input_float.softmax(dim=1).reshape(batch_size, num_classes, -1)
        target = self._flatten_target(target, batch_size, spatial_shape).to(device=input.device)
        target_index = self._target_to_matrix_index(target)

        matrix = self.M.to(device=input.device, dtype=torch.float32)
        alpha = self.alpha.to(device=input.device, dtype=torch.float32)
        target_distances = matrix[target_index]
        wasserstein_map = (target_distances * probs.transpose(1, 2)).sum(dim=2)

        true_pos = (alpha[target_index] * (1.0 - wasserstein_map)).sum(dim=1)
        all_error = wasserstein_map.sum(dim=1)
        denominator = 2.0 * true_pos + all_error
        loss = 1.0 - (2.0 * true_pos + self.smooth_nr) / (denominator + self.smooth_dr)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

if __name__ == '__main__':
    probs1_img = torch.tensor([0.5, 0.3, 0.1, 0.1]).unsqueeze(0).unsqueeze(2).unsqueeze(3).unsqueeze(4).expand(1,4,1,1,1)
    probs2_img = torch.tensor([0., 0., 0., 1.]).unsqueeze(0).unsqueeze(2).unsqueeze(3).unsqueeze(4).expand(1,4,1,1,1)

    print(probs2_img.shape)
    ## Create instance of tree-wasserstein module
    edges = [
        [6, 4, .0],
        [6, 5, .0],
        [4, 0, .0],
        [4, 1, .0],
        [5, 2, .0],
        [5, 3, .0],
    ]
    edges = assign_weight_to_level(edges, 1, 6, level=0)
    print(edges)

    treewass = WassersteinBasedLoss(edges, 6, 'cpu', alpha=0, beta=1)
    print(treewass.M)
    print(treewass.wasserstein_distance(probs1_img, probs2_img))
