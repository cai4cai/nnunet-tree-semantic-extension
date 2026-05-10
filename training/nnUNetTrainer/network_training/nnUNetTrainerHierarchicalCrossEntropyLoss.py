#    Copyright 2020 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
"""Hierarchical cross-entropy plus segmentation CE nnU-Net trainer.

This additive trainer corresponds to the reviewer-facing method label
``L_hxe+seg``. Soft-label CE from hierarchy distances is intentionally
deferred; this module uses hard dense targets for both HXE and CE.

Import verification:
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerHierarchicalCrossEntropyLoss import nnUNetTrainerHierarchicalCrossEntropyLossNoMirroring; print('Success!')"
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerHierarchicalCrossEntropyLoss import nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring; print('Success!')"
"""

import os

import numpy as np
import torch
from torch import nn

from nnunetv2.training.hierarchy.config import Reader
from nnunetv2.training.hierarchy.utils.utils import json_to_edge_list, load_json
from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss, DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.hierarchical_ce import HierarchicalCrossEntropyLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainerNoMirroring


class HXE_and_CE_loss(nn.Module):
    def __init__(self, hxe_loss, ce_loss, weight_hxe=1.0, weight_ce=1.0, ignore_label=None):
        super().__init__()
        self.hxe = hxe_loss
        self.ce = ce_loss
        self.weight_hxe = weight_hxe
        self.weight_ce = weight_ce
        self.ignore_label = None if ignore_label is None else int(ignore_label)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        ce_target = target
        if ce_target.ndim == net_output.ndim and ce_target.shape[1] == 1:
            ce_target = ce_target[:, 0]
        ce_target = ce_target.long()

        zero_loss = net_output.sum() * 0.0
        hxe_loss = self.hxe(net_output, target) if self.weight_hxe != 0 else zero_loss
        ce_loss = zero_loss
        if self.weight_ce != 0:
            if self.ignore_label is None or (ce_target != self.ignore_label).any():
                ce_loss = self.ce(net_output, ce_target)
        return self.weight_hxe * hxe_loss + self.weight_ce * ce_loss


class nnUNetTrainerHierarchicalCrossEntropyLoss(nnUNetTrainer):
    method_label = "L_hxe+seg"
    hxe_alpha = 0.5
    enable_soft_label_ce = False

    def _build_loss(self):
        if self.enable_soft_label_ce:
            raise NotImplementedError(
                "Soft-label CE for hierarchical targets is not implemented. "
                "Set enable_soft_label_ce=False to use hard dense CE with HXE."
            )

        base_loss = self._build_standard_segmentation_loss()

        hierarchy_path = os.path.join(os.environ.get('nnUNet_raw', ''), self.plans_manager.dataset_name, 'hierarchy.json')
        if not os.path.exists(hierarchy_path):
            print(f"WARNING: hierarchy.json not found at {hierarchy_path}. Using base loss (inference-only mode).")
            return self._build_base_loss_with_deep_supervision(base_loss)

        if self.label_manager.has_regions:
            # HXE and CE expect dense class-index targets, while region labels use nnU-Net's region target format.
            print("WARNING: HXE+CE is not compatible with region labels. Using base segmentation loss.")
            return self._build_base_loss_with_deep_supervision(base_loss)

        dataset_config = load_json(hierarchy_path)

        hierarchy = Reader(dataset_config)
        class_name_index = hierarchy.generate_node_index()
        edge_list = json_to_edge_list(dataset_config, weight=0, index_mapping=class_name_index)
        leaf_ids = sorted(hierarchy.get_subclass_index())
        if leaf_ids != list(range(len(leaf_ids))):
            print(
                "WARNING: HXE+CE requires hierarchy leaf labels to match dense nnU-Net class channels. "
                "Using base segmentation loss."
            )
            return self._build_base_loss_with_deep_supervision(base_loss)

        ce_kwargs = {}
        if self.label_manager.ignore_label is not None:
            ce_kwargs["ignore_index"] = int(self.label_manager.ignore_label)
        ce_loss = torch.nn.CrossEntropyLoss(**ce_kwargs)
        hxe_loss = HierarchicalCrossEntropyLoss(
            edge_list=edge_list,
            root_node=class_name_index['Label mapping'],
            id_classes=leaf_ids,
            alpha=self.hxe_alpha,
            ignore_label=self.label_manager.ignore_label,
        )
        loss = HXE_and_CE_loss(
            hxe_loss=hxe_loss,
            ce_loss=ce_loss,
            ignore_label=self.label_manager.ignore_label,
        )

        print('Edge lists:', edge_list)
        print('Root nodes:', class_name_index['Label mapping'])
        print('HXE alpha:', self.hxe_alpha)
        print('HXE+CE weights:', loss.weight_hxe, loss.weight_ce)

        return self._wrap_loss_for_deep_supervision(loss)

    def _build_standard_segmentation_loss(self):
        if self.label_manager.has_regions:
            return DC_and_BCE_loss({},
                                   {'batch_dice': self.configuration_manager.batch_dice,
                                    'do_bg': True, 'smooth': 1e-5, 'ddp': self.is_ddp},
                                   use_ignore_label=self.label_manager.ignore_label is not None,
                                   dice_class=MemoryEfficientSoftDiceLoss)
        return DC_and_CE_loss({'batch_dice': self.configuration_manager.batch_dice,
                               'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {}, weight_ce=1,
                              weight_dice=1, ignore_label=self.label_manager.ignore_label,
                              dice_class=MemoryEfficientSoftDiceLoss)

    def _build_base_loss_with_deep_supervision(self, base_loss):
        """Fallback when hierarchy.json is not available or usable."""
        return self._wrap_loss_for_deep_supervision(base_loss)

    def _wrap_loss_for_deep_supervision(self, loss):
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                # very strange and stupid interaction. DDP crashes and complains about unused parameters due to
                # weights[-1] = 0. Interestingly this crash doesn't happen with torch.compile enabled. Strange stuff.
                # Anywho, the simple fix is to set a very low weight to this.
                weights[-1] = 1e-6
            else:
                weights[-1] = 0

            # we don't use the lowest 2 outputs. Normalize weights so that they sum to 1
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)
        return loss


class _HXEFiveLevelHierarchy:
    hxe_alpha = 0.5


class nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring(
    _HXEFiveLevelHierarchy,
    nnUNetTrainerHierarchicalCrossEntropyLoss,
    nnUNetTrainerNoMirroring,
):
    pass


class nnUNetTrainerHierarchicalCrossEntropyLossNoMirroring(
    _HXEFiveLevelHierarchy,
    nnUNetTrainerHierarchicalCrossEntropyLoss,
    nnUNetTrainerNoMirroring,
):
    pass
