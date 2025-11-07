"""
CDAG utilities 

#   numpy, random, dataclasses, typing
#   pip install dowhy numpy sempler
"""

from __future__ import annotations
import numpy as np
import random
from dataclasses import dataclass
from typing import List, Sequence
from numpy.random import default_rng
from sempler.generators import dag_avg_deg
import networkx as nx
from dowhy import gcm

# --------------------------------------------------------------------------- #
#  density → avg-degree helper                                                #
# --------------------------------------------------------------------------- #
def get_avg_degree_from_density(num_vars: int, density: float) -> float:
    """
    Convert an edge-density fraction to an average degree.
    """
    max_edges = num_vars * (num_vars - 1) / 2
    return density * max_edges / num_vars

# --------------------------------------------------------------------------- #
#  random DAG from sempler                                                    #
# --------------------------------------------------------------------------- #
def _random_dag(p: int, density: float, seed: int | None = None) -> np.ndarray:
    """
    Generate a random DAG with p nodes and encode its edges in the matrix A such that:

    Returns
    -------
    A : np.ndarray, shape (p,p), dtype=int
    """
    # trivial one‑node (or zero‑node) DAG has no edges
    if p < 2:
        return np.zeros((p, p), dtype=int)

    # seed RNGs
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    # convert density → average degree
    max_edges = p * (p - 1) / 2
    avg_deg = density * max_edges / p

    # sample weighted adjacency via sempler
    W = dag_avg_deg(p, avg_deg, 1, 1, random_state=seed)
    # unpack if returned as (matrix, ordering)
    if isinstance(W, tuple):
        W = W[0]

    # threshold to get binary DAG adjacency B (1 = i→j)
    B = (W != 0).astype(int)

    # now build A so that for each i→j, A[i,j]=-1 and A[j,i]=+1
    A = B.T - B
    return A

# --------------------------------------------------------------------------- #
#  acyclicity check                                                            #
# --------------------------------------------------------------------------- #
def _is_acyclic(adj: np.ndarray) -> bool:
    """
    Check whether a directed graph is acyclic.
    """
    p = adj.shape[0]
    G = nx.DiGraph()
    G.add_nodes_from(range(p))

    # Add only the directed edges i -> j
    for i in range(p):
        for j in range(p):
            if adj[i, j] == -1 and adj[j, i] == 1:
                G.add_edge(i, j)

    return nx.is_directed_acyclic_graph(G)

# --------------------------------------------------------------------------- #
#  CDAG dataclass                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class CDAG:
    """
    Encoding of directed edges i→j in A:
    A[j, i] = +1   (arrowhead at j)
    A[i, j] = -1   (tail at i)
    """
    graph_structure: np.ndarray  # shape (k, k)
    clusters: List[str]

    def is_valid_partition(self) -> bool:
        """Returns True if the cluster DAG is acyclic."""
        return _is_acyclic(self.graph_structure)


def generate_dag_compat_cdag(
    cdag: CDAG,
    nodes_per_cluster: Sequence[int] | None = None,
    density_inner: float = 0.2,
    seed: int | None = None,
    use_cluster_prefix: bool = True,
    intra_keep_prob: float = .5,
) -> tuple[np.ndarray, List[str]]:
    """
    Expand a cluster‐level DAG into a full variable‐level
    DAG adjacency, plus the list of variable names.

    Encoding of directed edges i→j in A:
      A[j, i] = +1   (arrowhead at j)
      A[i, j] = -1   (tail at i)

    Setting intra_keep_prob < 1 induces breaks only inside clusters, possibly
    creating disconnected components, while preserving all inter-cluster wiring.
    """
    rng = default_rng(seed)
    k = len(cdag.clusters)
    if nodes_per_cluster is None:
        nodes_per_cluster = [3] * k
    if len(nodes_per_cluster) != k:
        raise ValueError("nodes_per_cluster length mismatch.")

    # build variable‐names and slicing offsets
    var_names: List[str] = []
    starts: List[int]   = []
    for cluster_idx, count in enumerate(nodes_per_cluster):
        starts.append(len(var_names))
        prefix = cdag.clusters[cluster_idx]
        if use_cluster_prefix:
            var_names.extend(f"{prefix}{i+1}" for i in range(count))
        else:
            var_names.extend(str(len(var_names) + i + 1) for i in range(count))
    p = len(var_names)

    def sl(c: int) -> slice:
        return slice(starts[c], starts[c] + nodes_per_cluster[c])

    # sample within‐cluster DAGs, then optionally drop *within-cluster* edges
    adj_full = np.zeros((p, p), dtype=int)
    for c in range(k):
        block = _random_dag(nodes_per_cluster[c], density_inner,
                            seed=seed+11)

        if intra_keep_prob < 1.0:
            arrowheads = np.argwhere(block == 1)  
            for (j_local, i_local) in arrowheads:

                # With probability (1 - intra_keep_prob), drop this edge
                if rng.random() >= intra_keep_prob:
                    block[j_local, i_local] = 0  # remove arrowhead at j
                    block[i_local, j_local] = 0  # remove tail at i
        
        adj_full[sl(c), sl(c)] = block

    # wire across clusters per the CDAG 
    for parent in range(k):
        for child in range(k):
            if cdag.graph_structure[child, parent] == 1:
                src_slice = sl(parent)
                tgt_slice = sl(child)

                max_sources = src_slice.stop - src_slice.start
                if max_sources <= 0:
                    continue
                
                weights = np.exp(-np.arange(max_sources))
                weights = weights / weights.sum()

                n_src = int(rng.choice(range(1, max_sources + 1), p=weights))
                src_idxs = rng.choice(range(src_slice.start, src_slice.stop),
                                      size=n_src, replace=False)
                tgt_idxs = list(range(tgt_slice.start, tgt_slice.stop))
                if not tgt_idxs:
                    continue

                for s in src_idxs:
                    t = int(rng.choice(tgt_idxs))
                    adj_full[t, s] = 1
                    adj_full[s, t] = -1

    # check: no directed cycles
    if not _is_acyclic(adj_full):
        raise RuntimeError("Cycles produced in expanded DAG!")

    return adj_full, var_names

def generate_cdag_structure(n_clusters: int,
                            density: float = 0.2,
                            seed: int | None = None) -> CDAG:
    """
    Sample a random cluster DAG (adjacency matrix) with `n_clusters` nodes.
    """
    adj = _random_dag(n_clusters, density, seed)
    names = [chr(65 + i) for i in range(n_clusters)]
    return CDAG(graph_structure=adj, clusters=names)


# --------------------------------------------------------------------------- #
#  Data simulation with DoWhy-GCM                                             #
# --------------------------------------------------------------------------- #
def simulate_gaussian_sem(
    adj: np.ndarray,
    n: int,
    seed: int | None = None
) -> np.ndarray:
    """
    Sample i.i.d. data from a linear Gaussian SEM defined by a DAG adjacency

    Parameters
    ----------
    adj : np.ndarray, shape (p, p)
    n : int
        Number of samples.
    seed : int or None
        RNG seed.

    Returns
    -------
    data : np.ndarray, shape (n, p)
        Simulated samples, columns X0 … X{p-1}.
    """
    rng = default_rng(seed)
    p = adj.shape[0]

    # draw structural coefficients B[i,j] for each directed edge i→j
    B = np.zeros((p, p), float)
    for i in range(p):
        for j in range(p):
            # detect i→j via our encoding
            if adj[i, j] == -1 and adj[j, i] == +1:
                # β ~ N(0, 1) (Gaussian distribution)
                B[i, j] = rng.normal(0, 1)  # Mean=0, StdDev=1 for Gaussian distribution

    # build a DiGraph for topological sort
    G = nx.DiGraph()
    G.add_nodes_from(range(p))
    for i in range(p):
        for j in range(p):
            if adj[i, j] == -1 and adj[j, i] == +1:
                G.add_edge(i, j)
    topo = list(nx.topological_sort(G))

    # allocate noise and data arrays
    eps = rng.normal(size=(n, p))
    data = np.zeros((n, p), float)

    # sample in topological order
    for j in topo:
        # find parents i→j
        parents = [i for i in range(p) if adj[i, j] == -1 and adj[j, i] == +1]
        if parents:
            # weighted sum of parents + noise
            data[:, j] = data[:, parents] @ B[parents, j] + eps[:, j]
        else:
            data[:, j] = eps[:, j]

    return data

# --------------------------------------------------------------------------- #
#  demo                                                                       #
# --------------------------------------------------------------------------- #
if __name__ == '__main__':
    my_cdag = generate_cdag_structure(4, density=0.3, seed=42)
    dag_adj, var_names = generate_dag_compat_cdag(my_cdag, nodes_per_cluster=[2, 3, 2, 4], seed=42)
    samples = simulate_gaussian_sem(dag_adj, n=500, seed=123)
    print("Variable names:", var_names)
    print("Sample matrix shape:", samples.shape)
