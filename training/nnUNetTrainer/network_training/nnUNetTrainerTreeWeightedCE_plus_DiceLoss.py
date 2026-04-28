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
import numpy as np
import os
import random
import torch

from nnunetv2.training.hierarchy.config import Reader
from nnunetv2.training.hierarchy.utils.utils import json_to_edge_list, assign_weight_to_level, load_json
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss, DC_and_BCE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.treesemantic import TreeWeightedCrossEntropyLoss, TreeWeighted_DC_and_CE_loss, TreeWeighted_CE_plus_Dice_loss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainerNoMirroring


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


class nnUNetTrainerTreeWeightedCE_plus_DiceLoss(nnUNetTrainer):
    def __init__(self, *args, **kwargs):
        _seed_from_environment()
        super().__init__(*args, **kwargs)

    def _build_loss(self):
        dataset_config = load_json(os.path.join(os.environ['nnUNet_raw'], self.plans_manager.dataset_name, 'hierarchy.json'))

        hierarchy = Reader(dataset_config)
        class_name_index = hierarchy.generate_node_index()
        edge_list = json_to_edge_list(dataset_config, weight=0, index_mapping=class_name_index)
        edge_list = self.initalise_edge_weights(edge_list, class_name_index['Label mapping'])

        alpha, beta = self.initialise_alpha_beta()
        print('Edge lists:', edge_list)
        print('Root nodes:', class_name_index['Label mapping'])
        print('alpha, beta:', alpha, beta)

        loss = TreeWeighted_CE_plus_Dice_loss(dice_kwargs={'batch_dice': self.configuration_manager.batch_dice,
                                                        'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp},
                                            ce_kwargs={},
                                            weight_ce=alpha, weight_dice=beta,
                                            edge_list=edge_list, root_index=class_name_index['Label mapping'])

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

    def initalise_edge_weights(self, edge_list, root):
        edge_list = assign_weight_to_level(edge_list, 0.5, root=root, level=0)
        return edge_list

    def initialise_alpha_beta(self):
        return 0.5, 0.5

class nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring(nnUNetTrainerTreeWeightedCE_plus_DiceLoss, nnUNetTrainerNoMirroring):
    def initalise_edge_weights(self, edge_list, root):
        scaling_factor=2
        n_level = 7
        weights = [1 * scaling_factor ** i for i in range(n_level - 1)][::-1]
        weights = [w / max(weights) for w in weights]
        for i,w in enumerate(weights):
            edge_list = assign_weight_to_level(edge_list, w, root=root, level=i)
        return edge_list
