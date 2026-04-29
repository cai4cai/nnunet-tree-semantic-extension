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
"""Generalized Wasserstein Dice plus cross-entropy nnU-Net trainer.

Import verification:
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerGeneralizedWassersteinDiceLoss import nnUNetTrainerGeneralizedWassersteinDiceLossNoMirroring; print('Success!')"
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerGeneralizedWassersteinDiceLoss import nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring; print('Success!')"
"""

import os

import numpy as np
import torch
from torch import nn

from nnunetv2.training.hierarchy.config import Reader
from nnunetv2.training.hierarchy.utils.utils import assign_weight_to_level, json_to_edge_list, load_json
from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss, DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.treewasserstein import GeneralizedWassersteinDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainerNoMirroring


class GWDL_and_CE_loss(nn.Module):
    def __init__(self, gwdl_loss, ce_loss, weight_gwdl=1.0, weight_ce=1.0):
        super().__init__()
        self.gwdl = gwdl_loss
        self.ce = ce_loss
        self.weight_gwdl = weight_gwdl
        self.weight_ce = weight_ce

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        ce_target = target
        if ce_target.ndim == net_output.ndim and ce_target.shape[1] == 1:
            ce_target = ce_target[:, 0]
        ce_target = ce_target.long()

        gwdl_loss = self.gwdl(net_output, target) if self.weight_gwdl != 0 else 0
        ce_loss = self.ce(net_output, ce_target) if self.weight_ce != 0 else 0
        return self.weight_gwdl * gwdl_loss + self.weight_ce * ce_loss


class nnUNetTrainerGeneralizedWassersteinDiceLoss(nnUNetTrainer):
    hierarchy_level_weights = [1, 0.1, 0.01, 0.001, 0.0001]

    def _build_loss(self):
        base_loss = self._build_standard_segmentation_loss()

        hierarchy_path = os.path.join(os.environ.get('nnUNet_raw', ''), self.plans_manager.dataset_name, 'hierarchy.json')
        if not os.path.exists(hierarchy_path):
            print(f"WARNING: hierarchy.json not found at {hierarchy_path}. Using base loss (inference-only mode).")
            return self._build_base_loss_with_deep_supervision(base_loss)

        if self.label_manager.has_regions:
            # GWDL expects dense class-index targets, while region labels use nnU-Net's region target format.
            print("WARNING: GWDL+CE is not compatible with region labels. Using base segmentation loss.")
            return self._build_base_loss_with_deep_supervision(base_loss)

        if self.label_manager.ignore_label is not None:
            # GeneralizedWassersteinDiceLoss has no voxel mask support, so ignore labels cannot be skipped safely.
            print("WARNING: GWDL+CE does not support ignore_label targets. Using base segmentation loss.")
            return self._build_base_loss_with_deep_supervision(base_loss)

        dataset_config = load_json(hierarchy_path)

        hierarchy = Reader(dataset_config)
        class_name_index = hierarchy.generate_node_index()
        edge_list = json_to_edge_list(dataset_config, weight=0, index_mapping=class_name_index)
        edge_list = self.initalise_edge_weights(edge_list, class_name_index['Label mapping'])

        ce_loss = torch.nn.CrossEntropyLoss()
        gwdl_loss = GeneralizedWassersteinDiceLoss(
            edges=edge_list,
            root_node=class_name_index['Label mapping'],
            device=self.device,
        )
        loss = GWDL_and_CE_loss(gwdl_loss=gwdl_loss, ce_loss=ce_loss)

        print('Edge lists:', edge_list)
        print('Root nodes:', class_name_index['Label mapping'])
        print('GWDL+CE weights:', loss.weight_gwdl, loss.weight_ce)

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
        """Fallback when hierarchy.json is not available (inference-only mode)."""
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

    def initalise_edge_weights(self, edge_list, root):
        for level, weight in enumerate(self.hierarchy_level_weights):
            edge_list = assign_weight_to_level(edge_list, weight, root=root, level=level)
        return edge_list


class _GWDLFiveLevelHierarchyWeights:
    hierarchy_level_weights = [1, 0.1, 0.01, 0.001, 0.0001]


class nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring(
    _GWDLFiveLevelHierarchyWeights,
    nnUNetTrainerGeneralizedWassersteinDiceLoss,
    nnUNetTrainerNoMirroring,
):
    pass


class nnUNetTrainerGeneralizedWassersteinDiceLossNoMirroring(
    _GWDLFiveLevelHierarchyWeights,
    nnUNetTrainerGeneralizedWassersteinDiceLoss,
    nnUNetTrainerNoMirroring,
):
    pass
