import torch
from torch import Tensor, nn
from torch.nn import CrossEntropyLoss

from nnunetv2.training.hierarchy.utils.utils import get_direc_adj_mat, get_nb_levels_and_leaf_nodes, get_powerseries_mat, get_prob_all_node
from nnunetv2.training.loss.dice import SoftDiceLoss, MemoryEfficientSoftDiceLoss
from nnunetv2.utilities.helpers import softmax_helper_dim1


class TreeWeightedCrossEntropyLoss(nn.Module):
    """
    Custom loss that expects probabilities (already softmaxed).
    Internally, it converts them to log-probabilities and applies NLL loss.

    Args:
    """

    def __init__(self, inlier_classes=None, edge_list=None, root_index=None):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.inlier_classes = inlier_classes
        self.edge_list = edge_list
        if edge_list is not None:
            self.weight = torch.ones(root_index + 1, device=self.device)
            A = get_direc_adj_mat(root_index, self.edge_list, device=self.device)
            n, _ = get_nb_levels_and_leaf_nodes(A)
            self.A_sum = get_powerseries_mat(A, n, device=self.device)
            for p, c, w in edge_list:
                self.weight[c] = w #initialising weights based on edges

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            outputs (Tensor): logit of shape (N, C),
                            where N is batch size and C is number of classes.
            targets (Tensor): Class indices of shape (N,).

        Returns:
            loss (Tensor): The computed loss (scalar by default).
        """
        if self.edge_list is not None:
            outputs = self.compute_p_dagger(outputs, outputs.shape[1])
            targets = self.compute_p_dagger(targets, outputs.shape[1])

        # Convert probabilities -> log probabilities
        outputs = -1 * torch.log(outputs + 1e-6)  # Add small epsilon to avoid log(0)

        weight_expand = self.weight.reshape(1, len(self.weight), 1, 1, 1).expand_as(targets)
        loss_twce = (weight_expand * outputs * targets).sum(dim=1).mean()

        return loss_twce

    def compute_p_dagger(self, x: torch.Tensor, ndim) -> Tensor:
        if x.shape[1] == 1:
            zero_tensor = torch.zeros_like(x).expand(-1, ndim, -1, -1, -1)
            x = zero_tensor.clone().scatter_(1, x.long(), 1.0)
        else:
            x = x.softmax(dim=1)

        if self.edge_list is not None:
            x = get_prob_all_node(x, self.A_sum, self.inlier_classes)

        return x

class TreeWeightedSoftDiceLoss(SoftDiceLoss):
    def __init__(self, inlier_classes=None, edge_list=None, root_index=None, **kwargs):
        super().__init__(**kwargs)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.inlier_classes = inlier_classes
        self.edge_list = edge_list
        if edge_list is not None:
            self.weight = torch.ones(root_index + 1, device=self.device)
            A = get_direc_adj_mat(root_index, self.edge_list, device=self.device)
            n, _ = get_nb_levels_and_leaf_nodes(A)
            self.A_sum = get_powerseries_mat(A, n, device=self.device)
            for p, c, w in edge_list:
                self.weight[c] = w #initialising weights based on edges

    def forward(self, x, y, loss_mask=None):
        if self.edge_list is not None:
            x = self.compute_p_dagger(x, x.shape[1])
            y = self.compute_p_dagger(y, x.shape[1])

        # loss = super().forward(x, y, loss_mask)

        intersection = torch.sum(x * y, dim=(2,3,4))
        union = torch.sum(x.pow(2), dim=(2,3,4)) + torch.sum(y, dim=(2,3,4))

        dice_coef = (2 * intersection + self.smooth) / (union + self.smooth)  # (N, C)

        weight_expand = self.weight.reshape(1, len(self.weight)).expand_as(dice_coef)
        dice_coef *= weight_expand

        loss = 1 - torch.mean(dice_coef)

        return loss

    def compute_p_dagger(self, x: torch.Tensor, ndim) -> Tensor:
        if x.shape[1] == 1:
            zero_tensor = torch.zeros_like(x).expand(-1, ndim, -1, -1, -1)
            x = zero_tensor.clone().scatter_(1, x.long(), 1.0)
        else:
            x = x.softmax(dim=1)

        if self.edge_list is not None:
            x = get_prob_all_node(x, self.A_sum, self.inlier_classes)

        return x

class TreeWeighted_DC_and_CE_loss(nn.Module):
    def __init__(self, dice_kwargs, ce_kwargs, weight_ce=1, weight_dice=1,
                 inlier_classes=None, edge_list=None, root_index=None):
        super(TreeWeighted_DC_and_CE_loss, self).__init__()

        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        tw_args = {'inlier_classes': inlier_classes,
                   'edge_list': edge_list,
                   'root_index': root_index}
        ce_kwargs.update(tw_args)
        dice_kwargs.update(tw_args)

        self.ce = TreeWeightedCrossEntropyLoss(**ce_kwargs)
        self.dc = TreeWeightedSoftDiceLoss(**dice_kwargs)
        # self.dc = MemoryEfficientSoftDiceLoss(apply_nonlin=softmax_helper_dim1, **dice_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        target_dice = target
        mask = None

        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) \
            if self.weight_dice != 0 else 0
        ce_loss = self.ce(net_output, target) \
            if self.weight_ce != 0 else 0

        # print(dc_loss, ce_loss)
        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss
        return result

class TreeWeighted_CE_plus_Dice_loss(nn.Module):
    def __init__(self, dice_kwargs, ce_kwargs, weight_ce=1, weight_dice=1,
                 inlier_classes=None, edge_list=None, root_index=None):
        super(TreeWeighted_CE_plus_Dice_loss, self).__init__()

        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        tw_args = {'inlier_classes': inlier_classes,
                   'edge_list': edge_list,
                   'root_index': root_index}
        ce_kwargs.update(tw_args)

        self.ce = TreeWeightedCrossEntropyLoss(**ce_kwargs)
        self.dc = MemoryEfficientSoftDiceLoss(apply_nonlin=softmax_helper_dim1, **dice_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        target_dice = target
        mask = None

        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) \
            if self.weight_dice != 0 else 0
        ce_loss = self.ce(net_output, target) \
            if self.weight_ce != 0 else 0

        # print(dc_loss, ce_loss)
        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss
        return result


if __name__ == '__main__':
    #  2
    # / \
    #0   1
    
    edge_list = [(2, 0, 0.5), (2, 1, 0.5)]
    root_index = 2
    loss1 = torch.nn.CrossEntropyLoss()
    loss3 = TreeWeightedCrossEntropyLoss(edge_list=edge_list, root_index=root_index)
    loss6 = TreeWeighted_DC_and_CE_loss(dice_kwargs={}, ce_kwargs={}, weight_ce=1, weight_dice=1, edge_list=edge_list, root_index=root_index)
    loss7 = TreeWeighted_CE_plus_Dice_loss(dice_kwargs={}, ce_kwargs={}, weight_ce=1, weight_dice=1, edge_list=edge_list, root_index=root_index)

    device =torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0)
    a = torch.randn((1,2,1,1,1), dtype=torch.float32, device=device)
    b = torch.randint(0,2, (1,1,1,1,1), dtype=torch.float32, device=device)
    print(a.view(-1))
    print(b.view(-1))
    print(loss1(a,b[:,0].type(torch.long)))
    print(loss3(a, b))
    print(loss6(a, b))
    print(loss7(a, b))
