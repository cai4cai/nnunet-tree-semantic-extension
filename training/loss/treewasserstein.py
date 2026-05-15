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
