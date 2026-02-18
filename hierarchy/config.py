from __future__ import annotations

import math

import json


class Reader:
    def __init__(self, dataset_config, dataset_name=None):
        self.taxonomy = None
        self.dataset_config = dataset_config
        self.dataset_name = dataset_name
        self.read_json()
        self.inverted_subclass_mapping = self.build_inverted_mapping_subclass()
        self.subclass_mapping = {v: k for k, v in self.inverted_subclass_mapping.items()}
        if dataset_name == 'Phase_two':
            self.presence_validation()

    def read_json(self):
        if type(self.dataset_config) == str:
            with open(self.dataset_config, 'r') as f:
                self.dataset_config = json.load(f)[self.dataset_name]
            f.close()
        else:
            self.dataset_config = self.dataset_config
        self.taxonomy = self.dataset_config['Label mapping']

    def build_inverted_mapping_subclass(self):
        inv = {}

        def traverse(data):
            if isinstance(data, dict):
                for child, value in data.items():
                    if isinstance(value, dict):
                        traverse(value)
                    else:
                        inv[value] = child

        traverse(self.taxonomy)

        return inv

    def build_inverted_mapping_superclass_with_superclass_index_as_key(self, level):
        inv = {}
        count = 0

        def traverse(data, l):
            nonlocal count
            if isinstance(data, dict):
                if l == (level - 1):
                    for k, v in data.items():
                        inv[count] = k
                        count += 1
                for child, value in data.items():
                    traverse(value, l + 1)

        traverse(self.taxonomy, 0)

        return inv

    def get_all_parents(self, start=0):
        dic = {}
        count = start

        def traverse(data):
            nonlocal count
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, dict):
                        dic[k] = count
                        count += 1
                        traverse(v)

        traverse(self.taxonomy)

        return dic

    def get_subclass(self, subclass_index):
        return self.inverted_subclass_mapping.get(subclass_index, "Unknown")

    def get_subclass_value(self, subclass_name):
        return self.subclass_mapping[subclass_name]

    def get_subclass_index(self):
        # Extract the bottom-most subclasses, i.e., the values from all the dictionaries nested within the main dictionary
        all_values = []
        for k, v in self.subclass_mapping.items():
            all_values.append(v)

        all_values.sort()  # Sorting the values
        return all_values

    def presence_validation(self):
        v = list(self.inverted_subclass_mapping.keys())
        res = [ele for ele in range(max(v) + 1) if ele not in v]
        assert len(res) == 0, f"Class index are not consecutive. Missing {res}"

    def generate_node_index(self):
        class_name_index = self.subclass_mapping.copy()
        superclass_name_index = self.get_all_parents(start=max(class_name_index.values()) + 1)
        class_name_index.update(superclass_name_index)
        class_name_index.update({'Label mapping': max(class_name_index.values()) + 1})
        return class_name_index

    def nodes_at_level(self, tree: dict, target: int) -> list[str]:
        """
        Return the names (dict keys) that sit exactly `target` levels
        below the root of a nested JSON/dict 'tree'.

        Parameters
        ----------
        tree : dict
            The nested dictionary (e.g. the parsed JSON you pasted).
        target : int
            Depth counted from the root. root == 0, its children == 1, ...

        Returns
        -------
        names : list[str]
            All key names that occur at the requested level.
            If `target` is deeper than the tree, an empty list is returned.
        """
        if target < 0:
            raise ValueError("`target` must be >= 0")

        # depth-first recursion -----------------------------------------------
        if target == 0:
            return list(tree.keys())

        names = []
        for key, val in tree.items():
            if isinstance(val, dict):  # only descend into dicts
                names.extend(self.nodes_at_level(val, target - 1))
        return names

    @staticmethod
    def map_leaf_to_level(tree: dict,
                          leaf_subset: set[int] | None,
                          node_idx: dict[str, int],
                          level: int) -> dict[int, int]:
        """
        Map each *leaf label* to the index of its ancestor that sits `level`
        steps below the root (root = 0).

        Parameters
        ----------
        tree        : the nested dictionary
        leaf_subset : set with the leaf integers you care about
                      (pass `None` to include *all* leaves)
        node_idx    : { node_name -> index } covering every inner node
        level       : which generation of ancestor to use

        Returns
        -------
        mapping : { leaf_label(int) -> ancestor_index(int) }
        """
        if level < 0:
            raise ValueError("`level` must be >= 0")

        out = {}

        def _walk(subtree: dict, path: list[str]):
            for name, child in subtree.items():
                if isinstance(child, dict):
                    _walk(child, path + [name])
                else:  # ----- leaf reached
                    leaf_id = child
                    if leaf_subset is None or leaf_id in leaf_subset:
                        if level > len(path):
                            raise ValueError(
                                f"Tree depth ({len(path)}) is shallower "
                                f"than requested level ({level})."
                            )
                        elif level == len(path):
                            out[leaf_id] = leaf_id
                        else:
                            ancestor_name = path[level]
                            out[leaf_id] = node_idx[ancestor_name]

        _walk(tree, [])
        return out

    @staticmethod
    def to_uniform_depth(tree: dict,
                         pad_key: str = "__leaf__") -> dict:
        """
        Return a *new* tree where every primitive leaf (int/str/…)
        has been pushed down so that its depth == maxDepth of the
        original tree.

        Parameters
        ----------
        tree     : dict
            The original nested mapping.
        pad_key  : str (default="__leaf__")
            Key name used for every artificially-inserted level.
            Change it if you prefer something else.

        Returns
        -------
        new_tree : dict
            Deep-copied structure with uniform leaf depth.
        """

        # ───────────────────────────────────────────────────────────────
        # 1) find maxDepth ------------------------------------------------
        def _max_depth(node, depth=0):
            if isinstance(node, dict) and node:  # non-empty dict
                return max(_max_depth(v, depth + 1) for v in node.values())
            return depth  # primitive leaf

        max_depth = _max_depth(tree)

        # ───────────────────────────────────────────────────────────────
        # 2) rebuild tree, padding shallow leaves ------------------------
        def _pad(node, depth: int, last_key: str | None):
            if isinstance(node, dict):
                # Recurse, passing the current key name downwards
                return {k: _pad(v, depth + 1, k) for k, v in node.items()}

            # Primitive leaf → wrap it so that final depth == max_depth
            missing = max_depth - depth
            wrapped = node
            pad_key = last_key  # use closest ancestor’s key

            for _ in range(missing):
                wrapped = {pad_key: wrapped}  # repeat the same key each step
            return wrapped

        return _pad(tree, depth=0, last_key=None)

if __name__ == '__main__':
    from nnunetv2.training.hierarchy.utils.utils import json_to_edge_list, assign_weight_to_level, to_wv

    path = r'C:\Users\Junwen\PycharmProjects\nnunet_data\nnUNet_raw\Dataset852_TotalSegMRI_total_3mm_1088subj\hierarchy.json'
    with open(path, 'r') as f:
        dataset_config = json.load(f)
    f.close()

    # Example usage
    taxonomy = Reader(dataset_config)
    class_name_index = taxonomy.generate_node_index()
    class_name_index_reverse = {i: j for j, i in class_name_index.items()}
    edge_list = json_to_edge_list(dataset_config, weight=0, index_mapping=class_name_index)
    edge_list = assign_weight_to_level(edge_list, 1, root=class_name_index['Label mapping'], level=0)
    edge_list = assign_weight_to_level(edge_list, 0.1, root=class_name_index['Label mapping'], level=1)

    for i,j,k in edge_list:
        print(class_name_index_reverse[i], '->', class_name_index_reverse[j], k)

    path = r'C:\Users\Junwen\PycharmProjects\nnunet_data\nnUNet_raw\Dataset3062_mindaomic_remap\hierarchy.json'
    with open(path, 'r') as f:
        dataset_config = json.load(f)
    f.close()

    # Example usage
    taxonomy = Reader(dataset_config)
    class_name_index = taxonomy.generate_node_index()
    class_name_index_reverse = {i:j for j,i in class_name_index.items()}
    edge_list = json_to_edge_list(dataset_config, weight=0.0, index_mapping=class_name_index)
    for i, j in enumerate([1, 0.5, 0.25, 0.125, 0.0625]):
        edge_list = assign_weight_to_level(edge_list, j, root=class_name_index['Label mapping'], level=i)
    wv = to_wv(edge_list, root=class_name_index['Label mapping'], device='cuda')

    for i,j,k in edge_list:
        print(class_name_index_reverse[i], '->', class_name_index_reverse[j], k, wv[j].item(), math.isclose(k, wv[j].item(), abs_tol=1e-6))