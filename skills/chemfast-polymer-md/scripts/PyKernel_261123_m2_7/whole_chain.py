"""Restore covalently connected coordinates independently in each NPT frame."""

import networkx as nx
import numpy as np
from numba import njit


def chain_tree(graph, chain_ids):
    parent = np.full(len(chain_ids), -1, dtype=np.int64)
    order = []
    for members in nx.connected_components(graph):
        if len(set(chain_ids[list(members)])) != 1:
            raise ValueError('A bonded component spans more than one mapped chain')
        root = min(members)
        order.append(root)
        for i, j in nx.bfs_edges(graph, source=root):
            parent[j] = i
            order.append(j)
    if len(order) != len(chain_ids) or (parent < 0).sum() != len(np.unique(chain_ids)):
        raise ValueError('Bonded components must cover the complete mapped chains')
    return np.asarray(order), parent


@njit(cache=True)
def restore_chain(raw, box, order, parent):
    whole = raw.copy()
    for i in order:
        p = parent[i]
        if p >= 0:
            for k in range(3):
                delta = raw[i, k] - raw[p, k]
                whole[i, k] = whole[p, k] + delta - box[k]*np.rint(delta/box[k])
    return whole
