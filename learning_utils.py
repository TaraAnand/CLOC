from __future__ import annotations
from scipy import stats 

import itertools
from itertools import combinations
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from causallearn.search.ConstraintBased.PC import pc as cl_pc
from causallearn.utils.cit import CIT, FisherZ  
from causallearn.graph.Endpoint import Endpoint
from causallearn.utils import GraphUtils 
from causallearn.graph.Dag          import Dag
from causallearn.graph.GraphNode import GraphNode
from causallearn.utils.DAG2CPDAG import dag2cpdag
from causallearn.graph.GeneralGraph import GeneralGraph

import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms.d_separation import d_separated
from graph_utils import adj, skeleton
from collections import defaultdict
import functools

from hyppo.conditional import FCIT, KCI, PartialDcorr, ConditionalDcorr
from hyppo.independence import Hsic
import math

##############################################################################
# logging                                                                    #
##############################################################################
logging.basicConfig(level=logging.INFO,
                    format="[%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("ccpdag")

##############################################################################
# 1. Adjacency‑matrix helpers                                                #
##############################################################################

def make_complete_graph(p: int) -> np.ndarray:
    A = np.ones((p, p), dtype=np.int8)
    np.fill_diagonal(A, 0)
    return A

def are_adjacent(A: np.ndarray, i: int, j: int) -> bool:
    return (A[i, j] > 0) or (A[j, i] > 0)

def is_directed(A: np.ndarray, i: int, j: int) -> bool:
    return A[i, j] == 2 and A[j, i] == 0

def is_undirected(A: np.ndarray, i: int, j: int) -> bool:
    return A[i, j] == 1 and A[j, i] == 1

def orient_edge(A: np.ndarray, i: int, j: int):
    if is_directed(A, i, j):
        return
    if not _are_adjacent(A, i, j):
        raise ValueError(f"No edge between {i} and {j}")
    A[i, j] = -1
    A[j, i] = 1

##############################################################################
# 2. CCPDAG container                                                        #
##############################################################################

@dataclass
class CCPDAG:
    clusters: List[str]
    adj_mat: np.ndarray  

    independence_arcs: np.ndarray = field(init=False)
    separation_marks:  list = field(init=False)
    connection_marks:  list = field(init=False)

    def __post_init__(self):
        p = len(self.clusters)
        if self.adj_mat.shape != (p, p):
            raise ValueError("graph shape mismatch")
        np.fill_diagonal(self.adj_mat, 0)
        self.independence_arcs = np.full((p, p, p), np.nan)
        self.separation_marks  = [[[[] for _ in range(p)] for _ in range(p)] for _ in range(p)]
        self.connection_marks  = [[[[] for _ in range(p)] for _ in range(p)] for _ in range(p)]

    def _idx(self, trio: Sequence[str]) -> Tuple[int, int, int]:
        return tuple(self.clusters.index(t) for t in trio)

    def add_indep_arc(self, trio: Sequence[str], value: int):
        a, b, c = self._idx(trio)
        self.independence_arcs[a, b, c] = value
        self.independence_arcs[c, b, a] = value

    def add_sep_mark(self, from_triple: Sequence[str], to_triple: Sequence[str]):
        a, b, c = self._idx(from_triple)
        x, y, z = self._idx(to_triple)
        self.separation_marks[a][b][c].append(self.clusters[z])
        self.separation_marks[c][b][a].append(self.clusters[z])
        self.separation_marks[x][y][z].append(self.clusters[a])
        self.separation_marks[z][y][x].append(self.clusters[a])

    def add_conn_mark(self, triple: Sequence[str], subset: Sequence[str]):
        a, b, c = self._idx(triple)
        self.connection_marks[a][b][c].append(list(subset))
        self.connection_marks[c][b][a].append(list(subset))

    def get_indep_arc(self, trio: Sequence[str]):
        a, b, c = self._idx(trio)
        val = self.independence_arcs[a, b, c]
        if np.isnan(val):
            val = self.independence_arcs[c, b, a]
            if np.isnan(val):
                return 0
        return int(val)

    def get_sep_mark(self, trio: Sequence[str]):
        a, b, c = self._idx(trio)
        return self.separation_marks[a][b][c] or self.separation_marks[c][b][a] or 0

    def get_conn_mark(self, trio: Sequence[str]):
        a, b, c = self._idx(trio)
        return self.connection_marks[a][b][c] or self.connection_marks[c][b][a] or 0

    # ---------------- edge orientation -------------
    def orient_edge(self, X: str, Y: str):
        i, j = self.clusters.index(X), self.clusters.index(Y)
        orient_edge(self.adj_mat, i, j)

##############################################################################
# 3.  Comparison learning                                                    #
##############################################################################

def get_CPDAG_from_DAG(dag_adj: np.ndarray) -> np.ndarray:
    p, q = dag_adj.shape
    if p != q:
        raise ValueError(f"Expected square matrix, got shape {dag_adj.shape}")

    # 1) Build a GeneralGraph with p nodes
    nodes = [GraphNode(f"X{i}") for i in range(p)]
    G = GeneralGraph(nodes)

    # 2) Add directed edges wherever dag_adj encodes i → j
    for i in range(p):
        for j in range(p):
            if dag_adj[i, j] == -1 and dag_adj[j, i] == +1:
                G.add_directed_edge(nodes[i], nodes[j])

    # 3) Compute the CPDAG (internal causal‑learn codes: -1 tail, +1 head)
    cp = dag2cpdag(G)
    A = cp.graph.copy() 

    # 4) Recode undirected edges
    undirected = (A == 1) & (A.T == 1)
    A[undirected] = -1

    return A.astype(int)

def get_CPDAG(dist, alpha: float = 1e-5, oracle_mode = True) -> Dict[str, Any]:
    if oracle_mode:  
        return {"graph": get_CPDAG_from_DAG(dist), "counter": 0}

    count = {"n": 0}
    orig_fz = FisherZ.__call__

    def counting_call(self, X, Y, condition_set=None):
        count["n"] += 1
        return orig_fz(self, X, Y, condition_set)

    FisherZ.__call__ = counting_call

    try:
        cg = cl_pc(
            data=dist,
            alpha=alpha,
            indep_test_method="fisherz",  
            stable=True, 
            approx = False
        )
    finally:
        FisherZ.__call__ = orig_fz

    cpdag_adj = cg.G.graph
    return {"graph": cpdag_adj, "counter": count["n"]}

# ─────────────────────────────────────────────────────────────────────────────
def get_full_ccpdag_from_dag(dist, partition, oracle_mode = True):
    """
    Wrapper that learns / extracts a CPDAG, then clusters it
    into a cluster CPDAG (for PC-then-Cluster approach).

    Parameters
    ----------
    dist : data matrix / DataFrame.
                  • adjacency_matrix  → oracle mode = True
                  • data     → set oracle mode = False
    partition    : partition dict (clusters, names)

    Returns
    -------
    {"ccpdag": <CCPDAG-object>, "counter": <int>}
    """
    cpdag_res = get_CPDAG(dist, oracle_mode = oracle_mode) 

    cpdag   = cpdag_res["graph"]     
    counter = cpdag_res["counter"]   
    ccpdag = cluster_CPDAG(cpdag, partition)  

    return {"ccpdag": ccpdag, "counter": counter}

# ─────────────────────────────────────────────────────────────────────────────
def get_naive_ccpdag_from_cdag(cdag) -> np.ndarray:
    """
    Run PC over the clusters
    """
    
    dag_adj = cdag.graph_structure
    p = dag_adj.shape[0]

    nodes = [GraphNode(f"X{i}") for i in range(p)]
    G = GeneralGraph(nodes)

    # add directed edges i→j wherever dag_adj[i,j]==-1 AND dag_adj[j,i]==+1
    for i in range(p):
        for j in range(p):
            if dag_adj[i, j] == -1 and dag_adj[j, i] == +1:
                G.add_directed_edge(nodes[i], nodes[j])

    # convert CDAG structure → CPDAG from causal-learn
    cpdag_graph = dag2cpdag(G)
    A = cpdag_graph.graph.copy()  

    # re‑encode undirected edges (+1/+1) → (−1/−1)
    undirected_mask = (A == 1) & (A.T == 1)
    A[undirected_mask] = -1

    return A.astype(int)
# ─────────────────────────────────────────────────────────────────────────────
def cluster_CPDAG(
    cpdag_adj: np.ndarray,
    partition: Dict[str, Any]
) -> CCPDAG:
    """
    Collapse a variable‐level CPDAG into a cluster‐level CCPDAG. (PC-then-cluster approach)

    Parameters
    ----------
    cpdag_adj : adjacency of the variable‐level CPDAG.
    partition : dict
        {
          "names": List[str],            # ordered list of cluster names
          "clusters": Dict[str, List[int]]  # cluster_name → list of var‐indices
        }

    Returns
    -------
    CCPDAG
        Cluster‐level CPDAG with .names and .graph attributes.
    """
    # map each variable index → its cluster name
    var2clus: Dict[int, str] = {}
    for clus_name in partition["names"]:
        for vidx in partition["clusters"][clus_name]:
            var2clus[vidx] = clus_name

    clus_names: List[str] = partition["names"]
    k = len(clus_names)

    # helper to detect directed i→j
    def _is_directed(a: int, b: int) -> bool:
        return cpdag_adj[b, a] == 1 and cpdag_adj[a, b] == -1

    # initialize edge‐type matrix
    edge_types = np.full((k, k), np.nan, dtype=object)

    for i, j in zip(*np.where(cpdag_adj != 0)):
        if i >= j:
            continue 
        ci = list(var2clus.values())[i]
        cj = list(var2clus.values())[j]
        
        if ci == cj:
            continue  # ignore intra‐cluster

        i_idx = clus_names.index(ci)
        j_idx = clus_names.index(cj)

        if _is_directed(i, j):
            edge_types[i_idx, j_idx] = "directed"
        elif _is_directed(j, i):
            edge_types[j_idx, i_idx] = "directed"
        else:
            # undirected if not already oriented
            if pd.isna(edge_types[i_idx, j_idx]) and pd.isna(edge_types[j_idx, i_idx]):
                edge_types[i_idx, j_idx] = edge_types[j_idx, i_idx] = "undirected"
    # build cluster‐level adjacency
    A = np.zeros((k, k), dtype=np.int8)
    for m in range(k):
        for n in range(k):
            et = edge_types[m, n]
            if et == "directed":
                A[m, n] = -1
                A[n, m] = 1
            elif et == "undirected":
                A[m, n] = A[n, m] = -1

    return CCPDAG(clusters=clus_names, adj_mat=A)



##############################################################################
# 4.  CLOC utils                                                             #
##############################################################################

def cluster_dsep(
    dag_adj: np.ndarray,
    partition: dict,
    X_vars: list[str],
    Y_vars: list[str],
    Z_vars: list[str] | None = None) -> bool:
    """
    Return True iff *all* X_vars are d‑separated from *all* Y_vars
    given Z_vars in the DAG encoded by dag_adj.

    Encoding:
      - directed i→j : dag_adj[i,j] = -1  &  dag_adj[j,i] = +1
      - no edge      : dag_adj[i,j] = dag_adj[j,i] = 0
    """
    # reconstruct var_names in same order as dag_adj
    var_names = []
    for clus in partition["names"]:
        var_names.extend(partition["clusters"][clus])
    p = dag_adj.shape[0]
    if len(var_names) != p:
        raise ValueError(f"dag_adj is {p}×{p} but got {len(var_names)} vars")

    mask = (dag_adj == -1) & (dag_adj.T == +1)
    G = nx.DiGraph()
    G.add_nodes_from(var_names)
    for i, j in zip(*np.where(mask)):
        G.add_edge(var_names[i], var_names[j])

    # d‑separation test on sets
    Xset = set(X_vars)
    Yset = set(Y_vars)
    Zset = set(Z_vars or [])

    # True iff X ⫫ Y | Z
    return d_separated(G, Xset, Yset, Zset)

# ---------------------------------------------------------------------------
# variables that belong to a given cluster by prefix match
# ---------------------------------------------------------------------------
def get_vars_in_clus(cluster: str,
                     dag_names: list[str]) -> list[str]:
    """Return every variable whose name starts with the cluster’s prefix."""
    return [v for v in dag_names if v.startswith(cluster)]


# ---------------------------------------------------------------------------
# enumerate **simple paths** (length ≥ 4) in an adjacency matrix (for separation marks, currently unused)
# ---------------------------------------------------------------------------
def get_all_paths(A: np.ndarray, names: list[str]) -> list[list[str]]:
    """
    Undirected simple paths of length ≥ 4 (used later for separation-marks).
    The result is *direction-free*; a path and its reverse appear only once.
    """
    from itertools import combinations

    p = len(names)
    undirected = (A + A.T) > 0          # skeleton
    paths: list[list[str]] = []
    seen = set()

    def dfs(cur, tgt, visited):
        if len(visited) >= 4 and cur == tgt:
            key = tuple(sorted(visited))
            if key not in seen:
                seen.add(key)
                paths.append(visited[:])
            return
        for nxt in range(p):
            if undirected[cur, nxt] and nxt not in visited:
                visited.append(nxt)
                dfs(nxt, tgt, visited)
                visited.pop()

    for i, j in combinations(range(p), 2):
        dfs(i, j, [i])
    
    return [[names[idx] for idx in path] for path in paths]

# ---------------------------------------------------------------------------
# fill the  X–Z–Y **independence-arc** codes inside a CCPDAG
# ---------------------------------------------------------------------------
def apply_indep_arcs(ccpdag: CCPDAG,
                     dist: np.ndarray,              
                     partition: dict[str, list[str]],
                     sepSets: dict[tuple[str, str], list[str]],
                     counter: int = 0) -> dict[str, Any]:
    """
    Mutates `ccpdag` in-place, adding the 0/1/2/3 codes corresponding to independence arcs 
    Returns {"ccpdag": ccpdag, "counter": <#CI tests>}.
    """
    names = ccpdag.clusters
    Aclus = ccpdag.adj_mat
    p_clus = len(names)
    clus_vars   = partition["clusters"]
    var_names = []
    
    for cluster_name in partition['names']:
        var_names.extend(partition['clusters'][cluster_name])
    var_to_idx = {name: i for i, name in enumerate(var_names)}

    oracle_mode = dist.ndim == 2 and dist.shape[0] == dist.shape[1] 
    if oracle_mode:
        dag_adj = dist
    else:
        data_mat = dist

    # ---------- enumerate all (X,Z,Y) triples that *could* carry an arc ------
    triples: list[tuple[str, str, str]] = []
    
    for z in range(p_clus):
        nbrs = _undirected_neighbours(Aclus, z)
        
        if len(nbrs) < 2:
            continue
        for x, y in itertools.combinations(nbrs, 2):
            X, Y, Z = names[x], names[y], names[z]
            if Aclus[x, y] == 0 and Aclus[y, x] == 0:   # X and Y not adjacent
                triples.append((X, Z, Y))
            else:                                     
                for order in [(X, Z, Y), (X, Y, Z), (Y, X, Z)]:
                    ccpdag.add_indep_arc(order, 0)
                # TO DO: add test over 4-tuple for independence arcs of shielded triplets

    # ---------- test each triple --------------------------------------------
    for Xc, Zc, Yc in triples:
        X_vars = clus_vars[Xc]
        Y_vars = clus_vars[Yc]
        Z_vars = clus_vars[Zc]

        # marginal dependence of Z on sep-set for (X,Y)
        marg = Zc in sepSets.get((Xc, Yc), [])

        # conditional dependence X ⟂̸ Y | Z ?
        if oracle_mode:
            cond = (not marg) and (not cluster_dsep(dag_adj, partition, X_vars, Y_vars, Z_vars))
        else:
            Xd = data_mat[:, [var_to_idx[v] for v in X_vars]]
            Yd = data_mat[:, [var_to_idx[v] for v in Y_vars]]
            Zd = (None if not Z_vars else
                  data_mat[:, [var_to_idx[v] for v in Z_vars]])

            cond = (not marg) and is_connected_gauss(Xd, Yd, Zd)    #TO DO: abstract for different kinds of dta tests
            counter += 1

        code = 1 if (marg and not cond) else 2 if (cond and not marg) else 3
        ccpdag.add_indep_arc((Xc, Zc, Yc), code)

    return {"ccpdag": ccpdag, "counter": counter}

# ---------------------------------------------------------------------------
# populate connection-marks (“arc code == 2 or 3 but re-connects”)
# ---------------------------------------------------------------------------


def apply_conn_marks(ccpdag,        # CCPDAG instance (see previous code)
                     dist,          # adj_matrix or data 
                     partition,     # partition dictionary
                     sepSets,       # sep_sets[X][Y] gives list of sep clusters
                     counter=0,
                     alpha=0.05,
                     max_subset=100, # constrain search, how large can possible conditioning set be
                     oracle_mode = True):
    """
    Identifies where to add connection marks

    Returns
    -------
    {"ccpdag": ccpdag, "counter": <int>}
    """

    # undirected skeleton of the current cluster graph
    g_clus_ug = skeleton(ccpdag.adj_mat)
    clusters = partition["names"]
    clus_vars = partition["clusters"]
    all_vars = [v for vars_list in clus_vars.values() for v in vars_list]
    var_to_cluster = {var: cluster 
                      for cluster, vars in partition["clusters"].items() 
                      for var in vars}

    for Z_idx in range(len(clusters)):
        Z = clusters[Z_idx]
    
        nbrs = sorted(set(adj(Z_idx, g_clus_ug)) - {Z})
        if len(nbrs) < 2:
            continue

        for X_idx, Y_idx in combinations(nbrs, 2):
            if _are_adjacent(ccpdag.adj_mat, X_idx, Y_idx):
                continue

            X = clusters[X_idx]
            Y = clusters[Y_idx]

            if ccpdag.get_indep_arc([X, Z, Y]) == 1:
                continue

            # other neighbours of Z
            W_clusts = [w for w in nbrs if (w not in (X_idx, Y_idx) and _are_adjacent(ccpdag.adj_mat,w, X_idx)==False and _are_adjacent(ccpdag.adj_mat, w, Y_idx) == False)]
            W_cluster_names = [clusters[idx] for idx in W_clusts]
            if not W_clusts:
                continue
        
            X_vars = partition["clusters"][X]
            Y_vars = partition["clusters"][Y]
            base_S = [var for var in sepSets[(X, Y)] if var not in {X, Y}]

            found_subset = None
            iter_cnt     = 0

            data_arr = np.asarray(dist)
            # build name→column‐index map
            name2idx = {v: k for k, v in enumerate(all_vars)}

            # instantiate a single CIT on the whole data
            cit = CIT(data_arr, "fisherz")
            cit.counter = 0

            # iterate over variable subsets of W, breadth-first
            for k in range(1, min(len(W_clusts), max_subset)+1):
                for subset in combinations(W_cluster_names, k):
                    iter_cnt += 1
                    if iter_cnt >= max_subset:
                        break
                    
                    cond_vars = list(itertools.chain.from_iterable(
                                      partition["clusters"][s] for s in subset)) + \
                                list(itertools.chain.from_iterable(
                                      partition["clusters"][s] for s in base_S))
                
                    if oracle_mode:
                        sep = cluster_dsep(dist, partition, X_vars, Y_vars, cond_vars)
                        reconnects = not sep
                    else:
                        X_idx_list = [name2idx[v] for v in X_vars]
                        Y_idx_list = [name2idx[v] for v in Y_vars]
                        W_idx_list = [name2idx[v] for v in cond_vars] if cond_vars else []

                        # test all pairs (stop early if you find dependence TO DO: theoretically should find all possible connectors)
                        reconnects = False
                        for xi in X_idx_list:
                            for yi in Y_idx_list:
                                pval = cit(xi, yi, W_idx_list)
                                cit.counter += 1
                                if pval < alpha:
                                    reconnects = True
                                    break
                            if reconnects:
                                break

                        counter += cit.counter

                    if reconnects:
                        found_subset = list(set(var_to_cluster[var] for var in cond_vars if var in var_to_cluster))
                        break
                if found_subset or iter_cnt >= max_subset:
                    break

            # if found a subset that reconnects, register connection mark
            if found_subset:
                ccpdag.add_conn_mark([X, Z, Y], found_subset)

    return {"ccpdag": ccpdag, "counter": counter}

# -------------------------------------------------------------------------
#  dependence test (Gaussian) — “is_connected_gauss”
# -------------------------------------------------------------------------
def is_connected_gauss(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray | None,
    alpha: float = 0.001
) -> bool:
    """
    Returns True if X _and_ Y are dependent given Z (i.e. not d-separated)
    according to Fisher‑Z at level alpha.
    """
    if Z is None or Z.size == 0:
        data = np.hstack([X, Y])
        dx, dy = X.shape[1], Y.shape[1]
        cond_set = []    
    else:
        data = np.hstack([X, Y, Z])
        dx, dy, dz = X.shape[1], Y.shape[1], Z.shape[1]
        cond_set = list(range(dx + dy, dx + dy + dz))

    cit = CIT(data, "fisherz")

    # 3) test every pair (xi, yj)
    for i in range(dx):
        for j in range(dy):
            pval = cit(i, dx + j, cond_set)
            if pval < alpha:
                return True    # dependent
    return False

# -------------------------------------------------------------------------
# search for a separating set (clusters) between X and Y – “find_sepSet”
# -------------------------------------------------------------------------
def find_sepSet(x, y, input_obj, partition, max_size=10, counter=0, alpha=1e-5, oracle_mode = True):
    """
    Parameters
    ----------
    x, y      : cluster names (strings)
    input_obj : adj_matrix or data dist
    partition : {"names": [...], "clusters": {clus -> [vars]}}
    max_size  : largest conditioning set size to try
    counter   : running test counter (passed through)

    Returns
    -------
    {"sepSet": <list or None>, "tested": <int>, "counter": <int>}
    """
    clusters    = partition["names"]
    clus_vars   = partition["clusters"]
    all_vars = [v for vars_list in clus_vars.values() for v in vars_list]

    if x not in clusters or y not in clusters:
        raise ValueError("x / y not found in partition")

    pool = [c for c in clusters if c not in (x, y)]
    tested = 0
    
    # --- helper that decides CI for the current candidate S ---------------
    def sep_given(S):
        nonlocal tested, counter
        tested += 1
        X_vars = clus_vars[x]
        Y_vars = clus_vars[y]
        Z_vars = list(itertools.chain.from_iterable(clus_vars[c] for c in S)) or None
        
        if oracle_mode:
            sep = cluster_dsep(input_obj, partition, X_vars, Y_vars, Z_vars)
            counter += 1
            return sep     # True ⇢ independent
        else:
            df = pd.DataFrame(input_obj, columns=all_vars)
            Xd = df[X_vars].to_numpy()
            Yd = df[Y_vars].to_numpy()
            Zd = df[Z_vars].to_numpy() if Z_vars else None
            dep = is_connected_gauss(Xd, Yd, Zd, alpha=alpha)
            counter += 1
            return not dep # True ⇢ independent

    # --- breadth-first search over conditioning-set sizes -----------------
    for k in range(max_size + 1):
        if k == 0:
            if sep_given([]):
                return {"sepSet": [], "tested": tested, "counter": counter}
            continue

        for S in itertools.combinations(pool, k):
            if sep_given(S):
                return {"sepSet": list(S), "tested": tested, "counter": counter}
    return {"sepSet": None, "tested": tested, "counter": counter}

# -------------------------------------------------------------------------
# CLOC helpers
# -------------------------------------------------------------------------

def _are_adjacent(A: np.ndarray, i: int, j: int) -> bool:
    """
    True if *any* edge (directed, undirected, or bidirected)
    exists between i and j in our custom encoding.
    """
    return (A[i, j] != 0) or (A[j, i] != 0)


def _is_directed_edge(A: np.ndarray, i: int, j: int) -> bool:
    """
    True iff the matrix encodes a *directed* edge i → j, i.e.:

      A[j,i] == 1   (arrowhead at j)
      A[i,j] == -1  (tail   at i)
    """
    return (A[j, i] == 1) and (A[i, j] == -1)


def _undirected_neighbours(A: np.ndarray, idx: int) -> List[int]:
    """
    Return all neighbours of `idx`, ignoring edge‑direction
    (i.e. any non‑zero entry in either direction).
    """
    p = A.shape[0]
    return [j for j in range(p) if j != idx and _are_adjacent(A, idx, j)]

######################################################################################
# Application of orientation rules until none apply.                                 #
######################################################################################

def apply_orientation_rules(ccpdag, max_iter: int = 50):
    '''
    ccpdag: the ccpdag obj
    max_iter: caps # of orientations to apply (adjust for larger graphs)
    '''
    names   = list(ccpdag.clusters)

    A = ccpdag.adj_mat
    n = A.shape[0]

    # Rule 0: unshielded colliders
    for z in range(n):
        nbrs = _undirected_neighbours(A, z)
        if len(nbrs) < 2:
            continue
        for x, y in combinations(nbrs, 2):
            if _are_adjacent(A, x, y):
                continue
            if ccpdag.get_indep_arc([names[x], names[z], names[y]]) == 2:
                ccpdag.orient_edge(names[x], names[z])
                ccpdag.orient_edge(names[y], names[z])

    # Rules 1–5 (loop until none apply)
    changed = True
    iters   = 0
    while changed:
        iters += 1
        if iters > max_iter:
            print(A)
            raise RuntimeError("Exceeded max_iter in orientation rules")
        changed = False
        A = ccpdag.adj_mat

        # Rule 1
        for y in range(n):
            parents  = [p for p in range(n) if _is_directed_edge(A, p, y)]
            if not parents:
                continue
            adj_y    = _undirected_neighbours(A, y)
            for z in set(adj_y) - set(parents):
                
                if not (_are_adjacent(A, y, z) and not _is_directed_edge(A, y, z) and not _is_directed_edge(A, z, y)):
                    continue
                for x in parents:
                    if not _are_adjacent(A, x, z):
                        if ccpdag.get_indep_arc([names[x], names[y], names[z]]) == 1:
                            ccpdag.orient_edge(names[y], names[z])
                            changed = True
                            break
                if changed:
                    break
            if changed:
                break
        if changed:
            continue

        # Rule 2
        for z in range(n):
            for x in [p for p in range(n) if _is_directed_edge(A, p, z)]:
                for y in [c for c in range(n) if _is_directed_edge(A, z, c)]:
                    if _is_directed_edge(A, x, y) or _is_directed_edge(A, y, x):
                        continue
                    if _are_adjacent(A, x, y):
                        ccpdag.orient_edge(names[x], names[y])
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
        if changed:
            continue

        # Rule 3
        for z in range(n):
            pars = [p for p in range(n) if _is_directed_edge(A, p, z)]
            if len(pars) < 2:
                continue
            for x, y in combinations(pars, 2):
                if _are_adjacent(A, x, y):
                    continue
                for w in set(range(n)) - {x, y, z}:
                    cond1 = _are_adjacent(A, w, z) and not _is_directed_edge(A, w, z) and not _is_directed_edge(A, z, w)
                    cond2 = _are_adjacent(A, x, w) and not _is_directed_edge(A, x, w) and not _is_directed_edge(A, w, x)
                    cond3 = _are_adjacent(A, w, y) and not _is_directed_edge(A, w, y) and not _is_directed_edge(A, y, w)
                    if cond1 and cond2 and cond3:
                        if ccpdag.get_indep_arc([names[x], names[w], names[y]]) == 1:
                            ccpdag.orient_edge(names[w], names[z])
                            changed = True
                            break
                if changed:
                    break
            if changed:
                break
        if changed:
            continue

        # Rule 4
        for z in range(n):
            parents  = [p for p in range(n) if _is_directed_edge(A, p, z)]
            children = [c for c in range(n) if _is_directed_edge(A, z, c)]
            for x in parents:
                for y in children:
                    if _are_adjacent(A, x, y):
                        continue
                    for w in set(range(n)) - {x, y, z}:
                        cond1 = _are_adjacent(A, x, w) and not _is_directed_edge(A, x, w)
                        cond2 = _are_adjacent(A, w, y) and not _is_directed_edge(A, w, y)
                        cond3 = _are_adjacent(A, w, z)
                        if cond1 and cond2 and cond3:
                            if ccpdag.get_indep_arc([names[x], names[w], names[y]]) == 1:
                                ccpdag.orient_edge(names[w], names[y])
                                changed = True
                                break
                    if changed:
                        break
                if changed:
                    break
            if changed:
                break
        if changed:
            continue

        # Rule 5
        for z in range(n):
            nbrs = _undirected_neighbours(A, z)
            if len(nbrs) < 2:
                continue
            for x, y in combinations(nbrs, 2):
                if (_are_adjacent(A, x, y)
                   or ccpdag.get_indep_arc([names[x], names[z], names[y]]) != 3):
                    continue
                for w in set(nbrs) - {x, y}:
                    if _are_adjacent(A, x, w) or _are_adjacent(A, y, w):
                        continue
                    conn_temp = ccpdag.get_conn_mark([names[x], names[z], names[y]])
                    conn = 0 if conn_temp == 0 else [m for t in conn_temp for m in t]
                    
                    if conn and names[w] in conn and not _is_directed_edge(A, z, w) and not _is_directed_edge(A, w, z):
                        ccpdag.orient_edge(names[z], names[w])
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break

    return ccpdag

def _full_undirected_matrix(n: int) -> np.ndarray:
    """
    Build an n × n matrix whose off‑diagonal entries are undirected edges:
      - undirected i–j  →  A[i,j] = A[j,i] = -1
      - no edge         →  A[i,i] = 0
    """
    A = -np.ones((n, n), dtype=int)  # off‑diag = -1
    np.fill_diagonal(A, 0)           # diag = 0 (no self‑edges)
    return A


def CLOC(dist, partition, max_k: int = 50, oracle_mode: bool = True):
    """
    Three‐phase cluster‐PC algorithm

    Parameters
    ----------
    dist : np.ndarray or pd.DataFrame
        Oracle mode:  a square p×p DAG adjacency matrix  
        Data mode:    an n×p data table.
    partition : dict
        "names":    List[str] of cluster names  
        "clusters": Dict[str, List[str]] mapping each cluster name to
                    its member variable names.
    max_k : int
        Max conditioning‐set size for find_sepSet.
    oracle_mode : bool
        If True, treat `dist` as an oracle DAG; else as data.

    Returns
    -------
    dict with
        "ccpdag"  : CCPDAG object (with `.adj_mat` in the custom encoding)
        "counter" : total number of CI tests performed
    """
    # Skeleton on clusters
    clus_names = list(partition["names"])
    n_clust    = len(clus_names)

    G = _full_undirected_matrix(n_clust)

    # prepare sep‐set storage
    SepSets = {tuple(sorted((x, y))): None for x, y in combinations(clus_names, 2)}

    counter = 0

    # find and remove separating sets
    for i, X in enumerate(clus_names):
        for j, Y in enumerate(clus_names):
            if i >= j:
                continue
            if G[i, j] == 0:
                continue
            
            res = find_sepSet(
                X, Y,
                input_obj=dist,
                partition=partition,
                max_size=max_k,
                counter=0,
                oracle_mode=oracle_mode
            )
            counter += res["counter"]
            S = res["sepSet"]
            if S != None:
                SepSets[(X, Y)] = S
                G[i, j] = G[j, i] = 0

    ccpdag = CCPDAG(adj_mat=G, clusters=clus_names)

    # Orient independence arcs
    res1 = apply_indep_arcs(
        ccpdag=ccpdag,
        dist=dist,
        partition=partition,
        sepSets=SepSets,
        counter=0,
    )
    counter += res1["counter"]

    # Add connection marks
    res2 = apply_conn_marks(
        ccpdag=ccpdag,
        dist=dist,
        partition=partition,
        sepSets=SepSets,
        counter=0,
        oracle_mode=oracle_mode
    )
    counter += res2["counter"]

    # Apply the orientation rules
    ccpdag = apply_orientation_rules(ccpdag)

    return {"ccpdag": ccpdag, "counter": counter}