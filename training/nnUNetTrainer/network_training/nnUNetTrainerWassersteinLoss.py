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
import json
import os
import random

import numpy as np
import torch

from nnunetv2.training.hierarchy.config import Reader
from nnunetv2.training.hierarchy.utils.utils import json_to_edge_list, assign_weight_to_level, load_json
from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss, DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.treewasserstein import WassersteinBasedLoss
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainerNoMirroring
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs_NoMirroring import nnUNetTrainer_2000epochs_NoMirroring, nnUNetTrainer_4000epochs_NoMirroring


def _seed_from_environment():
    value = os.environ.get("NNUNET_RANDOM_SEED") or os.environ.get("NNUNET_SEED")
    if value is None:
        return
    seed = int(value)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Using NNUNET_RANDOM_SEED={seed}")


class nnUNetTrainerWassersteinLoss(nnUNetTrainer):
    def __init__(self, *args, **kwargs):
        _seed_from_environment()
        super().__init__(*args, **kwargs)

    def _build_loss(self):
        if self.label_manager.has_regions:
            base_loss = DC_and_BCE_loss({},
                                   {'batch_dice': self.configuration_manager.batch_dice,
                                    'do_bg': True, 'smooth': 1e-5, 'ddp': self.is_ddp},
                                   use_ignore_label=self.label_manager.ignore_label is not None,
                                   dice_class=MemoryEfficientSoftDiceLoss)
        else:
            base_loss = DC_and_CE_loss({'batch_dice': self.configuration_manager.batch_dice,
                                   'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {}, weight_ce=1, weight_dice=1,
                                  ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss)

        # Try to load hierarchy.json, fall back to base loss for inference-only mode
        hierarchy_path = os.path.join(os.environ.get('nnUNet_raw', ''), self.plans_manager.dataset_name, 'hierarchy.json')
        if not os.path.exists(hierarchy_path):
            print(f"WARNING: hierarchy.json not found at {hierarchy_path}. Using base loss (inference-only mode).")
            return self._build_base_loss_with_deep_supervision(base_loss)

        dataset_config = load_json(hierarchy_path)

        hierarchy = Reader(dataset_config)
        class_name_index = hierarchy.generate_node_index()
        edge_list = json_to_edge_list(dataset_config, weight=0, index_mapping=class_name_index)
        edge_list = self.initalise_edge_weights(edge_list, class_name_index['Label mapping'])

        alpha, beta = self.initialise_alpha_beta()

        loss = WassersteinBasedLoss(edges=edge_list,
                                    root_node=class_name_index['Label mapping'],
                                    id_classes=None,
                                    device=self.device,
                                    alpha=alpha,
                                    beta=beta,
                                    base_loss=base_loss)

        print('Edge lists:', edge_list)
        print('Root nodes:', class_name_index['Label mapping'])
        print('alpha, beta:', alpha, beta)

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
            # now wrap the loss
            loss = DeepSupervisionWrapper(loss, weights)
        return loss

    def _build_base_loss_with_deep_supervision(self, base_loss):
        """Fallback when hierarchy.json is not available (inference-only mode)."""
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            return DeepSupervisionWrapper(base_loss, weights)
        return base_loss

    def initalise_edge_weights(self, edge_list, root):
        edge_list = assign_weight_to_level(edge_list, 0.5, root=root, level=0)
        return edge_list

    def initialise_alpha_beta(self):
        return 0.5, 0.5


class nnUNetTrainerBaselineLoss(nnUNetTrainerWassersteinLoss):
    def initialise_alpha_beta(self):
        return 1.0, 0.0



class nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring(nnUNetTrainerWassersteinLoss, nnUNetTrainerNoMirroring):
    def initalise_edge_weights(self, edge_list, root):
        for i,j in enumerate([1, 0.1, 0.01, 0.001, 0.0001]):
            edge_list = assign_weight_to_level(edge_list, j, root=root, level=i)
        return edge_list
    
class nnUNetTrainerWassersteinLossNoMirroring(nnUNetTrainerWassersteinLoss, nnUNetTrainerNoMirroring):
    pass


class nnUNetTrainerBaselineLossNoMirroring(nnUNetTrainerBaselineLoss, nnUNetTrainerNoMirroring):
    pass


    def initalise_edge_weights(self, edge_list, root):
        scaling_parameter = 100
        n_level = 6
        for i, w in enumerate([1 * scaling_parameter ** i for i in range(n_level - 1)][::-1]):
            assigned_weight = w / (scaling_parameter ** (n_level - 2)) if scaling_parameter > 0 else 0
            edge_list = assign_weight_to_level(edge_list, assigned_weight, root=root, level=i)
        return edge_list
