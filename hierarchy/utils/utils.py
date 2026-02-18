from typing import List, Tuple, Dict, Optional

import json
from collections import defaultdict

import torch

def build_tree(edges):
    tree = defaultdict(list)
    for parent, child, weight in edges:
        tree[parent].append((child, weight))
    return tree

def find_lca(tree, root, node1, node2):
    if root is None:
        return None
    if root == node1 or root == node2:
        return root

    matching_children = []
    for child, _ in tree[root]:
        lca = find_lca(tree, child, node1, node2)
        if lca is not None:
            matching_children.append(lca)

    if len(matching_children) == 2:
        return root
    return matching_children[0] if matching_children else None

def find_leaf_node(edges):
    leaf_nodes = []
    tree = build_tree(edges)

    parents = tree.keys()
    for p in parents:
        for c, _ in tree[p]:
            if c not in parents:
                leaf_nodes.append(c)
    return leaf_nodes

def find_distance(tree, root, target, current_distance=0):
    if root is None:
        return float('inf')  # Not found
    if root == target:
        return current_distance

    for child, weight in tree[root]:
        dist = find_distance(tree, child, target, current_distance + weight)
        if dist != float('inf'):
            return dist

    return float('inf')

def distance_between_leaves(edges, root, leaf1, leaf2):
    # Build the tree as an adjacency list
    tree = build_tree(edges)

    # Find the LCA of the two leaf nodes
    lca = find_lca(tree, root, leaf1, leaf2)

    if lca is None:
        return -1  # If no LCA found, return -1 (shouldn't happen in a valid tree)

    # Find the distances from the LCA to each leaf
    distance1 = find_distance(tree, lca, leaf1)
    distance2 = find_distance(tree, lca, leaf2)

    return distance1 + distance2

def get_direc_adj_mat(root_node, edges, device):
    '''
    create directed adjacency matrix from undirected edge info based on root node. this will start at the root
    node 0 (level 1) loop over all edges to find adjacent nodes (level 2) and fill the corresponding entries in
    the adjacency matrix. In the next iteration it will find all edges that connect to the level 2 nodes etc. until
    there are no edges left and the adjacency matrix is filled.
    '''
    direc_adj_mat = torch.zeros(len(edges) + 1, len(edges) + 1, device=device)

    def recursion(parent_node, edges):
        for parent, child, weight in edges:
            if parent == parent_node:
                direc_adj_mat[parent][child] = 1
                recursion(child, edges)

    recursion(root_node, edges)
    return direc_adj_mat


def get_nb_levels_and_leaf_nodes(direc_adj_mat):
    ## get the number of levels by checking at which power the powermatrix is null
    l = 1
    powermat = direc_adj_mat
    while torch.sum(powermat) > 0:
        l += 1
        nodes_of_current_level = powermat[0, :]
        powermat = powermat @ direc_adj_mat
    leaf_nodes = nodes_of_current_level
    nb_levels = l
    return nb_levels, leaf_nodes

def get_edge_weights_in_order_of_parent_nodes(edges, direc_adj_mat, device):
    # assign edge weights to the parent nodes (since the edges are not directed, one has to look at the
    # adjacency matrix to see who is parent and who is child)
    weights = torch.zeros(len(edges), device=device).float()
    for e in edges:
        fr = e[0]
        to = e[1]
        w = e[2]

        if direc_adj_mat[fr, to]:  # "fr" is the parent node
            weights[to - 1] = w
        elif direc_adj_mat[to, fr]:  # "to" is the parent node
            weights[fr - 1] = w
        else:
            raise Exception("No parent found for this edge.")
    return weights

def get_powerseries_mat(direc_adj_mat, nb_levels, device):
    power_mat = direc_adj_mat
    powerseries_mat = torch.eye(direc_adj_mat.shape[0], device=device) + power_mat  # contribution from each node to its own summand
    for l in range(nb_levels - 1):
        power_mat = power_mat @ direc_adj_mat  # first iteration calculates contributions from child nodes, second iteration from grandchild nodes, etc.
        powerseries_mat += power_mat  # summing up matrices corresponds to summing up the different contributions
    return powerseries_mat

def get_prob_all_node(out, power_series_mat, inliner_class=None):
    # output have shape BCWH, C == n_class
    n_nodes = power_series_mat.shape[0]
    B,C,X,Y,Z = out.shape
    prob_all_node = torch.zeros((B,n_nodes,X,Y,Z), requires_grad=False, device=out.device)
    if inliner_class is not None:
        prob_all_node[:, inliner_class, :, :] = out
    else:
        prob_all_node[:, list(range(C)), :, :] = out
    return torch.einsum('cs,bsxyz->bcxyz', power_series_mat, prob_all_node)

def json_to_edge_list(json_data, weight=1.0, index_mapping=None):
    edges = []
    data = json_data.copy()

    if 'meta_data' in data.keys():
        data.pop('meta_data')
        data.pop('spatial_dim')

    # Recursive function to traverse JSON
    def traverse(parent, data):
        if isinstance(data, dict):
            for child, value in data.items():
                if index_mapping:
                    edges.append((index_mapping[parent], index_mapping[child], weight))  # Add edge with weight
                else:
                    edges.append((parent, child, weight))  # Add edge with weight
                if isinstance(value, dict):
                    traverse(child, value)  # Recursively traverse child nodes

    # Iterate over root level of JSON
    for root, children in data.items():
        traverse(root, children)

    return edges

def assign_weight_to_level(edge_list, weight, root, level=0):
    def recurse(root, l):
        nonlocal level
        for i,(p,c,w) in enumerate(edge_list):
            if p == root:
                if l == level:
                    edge_list[i] = (p,c,weight)
                recurse(c, l+1)

    recurse(root, 0)
    return edge_list

def find_leaf_nodes(edge_list):
    """
    Given a list of directed edges, return all leaf nodes.
    A leaf node is defined here as a node with no children
    (i.e., it does not appear as a parent in any edge).

    Args:
        edge_list (list of tuples): Each tuple is (parent, child).

    Returns:
        list: A list of node indices that are leaves.
    """
    # 1. Collect all unique nodes.
    nodes = set()
    for parent, child, _ in edge_list:
        nodes.add(parent)
        nodes.add(child)

    # 2. Build adjacency dict: parent -> [list of children].
    adjacency = {node: [] for node in nodes}
    for parent, child, _ in edge_list:
        adjacency[parent].append(child)

    # 3. Leaf nodes are those with no children in adjacency.
    leaf_nodes = [node for node, children in adjacency.items() if not children]
    return leaf_nodes

def find_nodes(edge_list, root, level):
    """
    find nodes at a specific level
    :param edge_list:
    :param root:
    :param level:
    :return:
    """
    lis = []
    def recurse(start, l):
        nonlocal level
        for i,(p,c,w) in enumerate(edge_list):
            if p == start:
                if l == level + 1:
                    if p not in lis:
                        lis.append(p)
                recurse(c, l+1)

    if level == -1:
        return find_leaf_nodes(edge_list)
    else:
        recurse(root, 0)
    return lis

def load_json(json_path):
    with open(json_path) as f:
        data = json.load(f)
    return data

def to_wv(edge_list, root, device='cuda'):
    wv = torch.ones(root + 1, device=device)
    for p, c, w in edge_list:
        wv[c] = w
    return wv