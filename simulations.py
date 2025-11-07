"""
Prerequisites
-------------
pip install causallearn dowhy pandas numpy tqdm pyarrow
"""

from __future__ import annotations
import time
from itertools import combinations
import pathlib
import pandas as pd
import numpy as np
from tqdm.auto import tqdm


from learning_utils import (get_full_ccpdag_from_dag,
                             CLOC,
                             get_naive_ccpdag_from_cdag)
from graph_gen_utils import (generate_cdag_structure,
                             generate_dag_compat_cdag,
                             simulate_gaussian_sem)
from graph_utils import cpdag_shd

def _count_edges(adj: np.ndarray) -> int:
    mask = (adj == -1) & (adj.T == +1)
    return int(np.sum(mask))

def _timeit(fun, *args, **kwargs):
    t0 = time.perf_counter()
    res = fun(*args, **kwargs)
    return res, time.perf_counter() - t0

# ---------------------------------------------------------------------------
#  run_once_oracle 
# ---------------------------------------------------------------------------
def run_once_oracle(cluster_count: int,
                    vars_per_clus: list[int],
                    samp_n: int,
                    rand_cdag_adj: np.ndarray,
                    var_names: list[str],
                    sample_dag_adj: np.ndarray,
                    partition: dict) -> pd.Series:
    
    def print_edges_simple(A, nodes):
        edges = []
        for i in range(len(A)):
            for j in range(len(A)):
                if A[i,j] == -1 and A[j,i] == 1:
                    # Only add edge if first characters are different
                    if nodes[i][0] != nodes[j][0]:
                        edges.append(f"{nodes[i]} → {nodes[j]}")
        return(edges)

    print("Oracle var-level")
    # --- oracle: variable-level CPDAG projected to clusters -----------------
    (oracle_var, t_oracle_var) = _timeit(
        get_full_ccpdag_from_dag,
        sample_dag_adj, partition)

    # --- oracle: full cluster learner (our Algorithm 1) --------------------
    print("Oracle CLOC")
    (oracle_cluster, t_oracle_cluster) = _timeit(
        CLOC, sample_dag_adj, partition)
    
    # --- naive “complete graph between clusters” ---------------------------
    # print("Naive")
    # naive_cluster_adj = get_naive_ccpdag_from_cdag(rand_cdag_adj)
    # print(naive_cluster_adj)

    # --- estimator: learn CPDAGs from generated data -----------------------
    data_mat = simulate_gaussian_sem(sample_dag_adj, n=samp_n, seed=999)

    print("Data var-level")
    (data_var, t_data_var) = _timeit(
        get_full_ccpdag_from_dag, data_mat, rand_cdag_adj, partition, oracle_mode = False)

    print("Data CLOC")
    (data_cluster, t_data_cluster) = _timeit(
        CLOC, data_mat, partition, oracle_mode = False)
    
    # ----------------------------------------------------------------------
    #  Structural Hamming Distance calculations (causallearn)               
    # ----------------------------------------------------------------------
    shd_oracle_ccpdag     = cpdag_shd(rand_cdag_adj.graph_structure,
                           oracle_cluster["ccpdag"].adj_mat)
    shd_oracle_clus_cpdag     = cpdag_shd(rand_cdag_adj.graph_structure, 
                                          oracle_var["ccpdag"].adj_mat)
    
    shd_app_res     = cpdag_shd(oracle_cluster["ccpdag"].adj_mat, 
                                          oracle_var["ccpdag"].adj_mat)

    shd_naive       = cpdag_shd(naive_cluster_adj,
                           oracle_cluster["ccpdag"].adj_mat)

    shd_clus_cpdag  = cpdag_shd(oracle_var["ccpdag"].adj_mat,
                           data_var["ccpdag"].adj_mat)

    shd_ccpdag      = cpdag_shd(oracle_cluster["ccpdag"].adj_mat,
                           data_cluster["ccpdag"].adj_mat)

# --- EXTRA GRAPH METRICS -----------------------------------------
    # Cluster-level
    cl_adj = rand_cdag_adj.graph_structure
    k = cluster_count
    cluster_edges    = _count_edges(cl_adj)
    cluster_avg_deg  = cluster_edges / k
    cluster_density  = cluster_edges / (k * (k - 1))
    
    cl_degs = cl_adj.sum(axis=0)
    cl_max_deg = int(cl_degs.max())
    cl_min_deg = int(cl_degs.min())

    # Variable‐level
    var_adj = sample_dag_adj
    n_nodes = int(sum(vars_per_clus))
    var_edges     = _count_edges(var_adj)
    var_avg_deg   = var_edges / n_nodes
    var_density   = var_edges / (n_nodes * (n_nodes - 1))
    
    var_degs = var_adj.sum(axis=0)
    var_max_deg = int(var_degs.max())
    var_min_deg = int(var_degs.min())

    v_structures = 0
    for k_idx in range(n_nodes):
        parents = np.where(var_adj[:, k_idx] == 1)[0]
        for i, j in combinations(parents, 2):
            if var_adj[i, j] == 0 and var_adj[j, i] == 0:
                v_structures += 1

    # 4) Build the output series including the new metrics
    out = pd.Series({
        "cluster_count":      cluster_count,
        "n_nodes":            n_nodes,
        "avg_nodes":          float(np.mean(vars_per_clus)),
        "sd_nodes":           float(np.std(vars_per_clus, ddof=1)),

        # cluster‐level metrics
        "cluster_edges":      cluster_edges,
        "cluster_avg_degree": cluster_avg_deg,
        "cluster_density":    cluster_density,
        "cluster_max_deg":    cl_max_deg,
        "cluster_min_deg":    cl_min_deg,

        # variable‐level metrics
        "var_edges":          var_edges,
        "var_avg_degree":     var_avg_deg,
        "var_density":        var_density,
        "var_max_deg":        var_max_deg,
        "var_min_deg":        var_min_deg,

        # v‑structures on the true DAG
        "v_structures":       v_structures,

        "samp_n":             samp_n,
        "shd_oracle_ccpdag":        shd_oracle_ccpdag,
        "shd_oracle_clus_cpdag":        shd_oracle_clus_cpdag,
        "shd_app_res":        shd_app_res,
        "shd_naive":          shd_naive,
        "shd_clus_cpdag":     shd_clus_cpdag,
        "shd_ccpdag":         shd_ccpdag,
        "time_oracle_clus_cpdag": t_oracle_var,
        "time_oracle_ccpdag":     t_oracle_cluster,
        "time_data_clus_cpdag":   t_data_var,
        "time_data_ccpdag":        t_data_cluster,
        "CI_ct_var":          data_var["counter"],
        "CI_ct_clus":         data_cluster["counter"],
        "CI_ct_var_oracle":          oracle_var["counter"],
        "CI_ct_clus_oracle":         oracle_cluster["counter"],
        "DAG": print_edges_simple(sample_dag_adj, var_names), 
        "TRUTH": rand_cdag_adj.graph_structure, 
        "CLOC": oracle_cluster["ccpdag"].adj_mat, 
        "PC-then-CLUS": oracle_var["ccpdag"].adj_mat,
    })
    return out
# ---------------------------------------------------------------------------
#  experiment grid                                                           
# ---------------------------------------------------------------------------
GRAPH_PARAMS = [
    dict(cluster_count=3, vars_per_clus=[1, 2, 1]),
    dict(cluster_count=5, vars_per_clus=[2, 2, 9, 9, 10]),
    dict(cluster_count=6, vars_per_clus=[3, 3, 14, 14, 15, 15]),
    dict(cluster_count=7, vars_per_clus=[3, 3, 3, 29, 30, 30, 30]),
    dict(cluster_count=8, vars_per_clus=[3, 3, 3, 3, 61, 61, 61, 61]),
    dict(cluster_count=9,  vars_per_clus=[3, 3, 3, 3, 100, 100, 100, 100, 100]),
]

SAMPLE_SIZES = [3000, 10000, 30000, 100000]

N_REPS = 20
OUT_CSV = "" #out_file_path

# ---------------------------------------------------------------------------
#  main loop                                                                
# ---------------------------------------------------------------------------
def main() -> None:
    out_rows = []
    for gp_idx, gp in enumerate(GRAPH_PARAMS, 1):
        for rep in tqdm(range(15, N_REPS + 1),
                        desc=f"Param-set {gp_idx}/{len(GRAPH_PARAMS)}",
                        unit="rep"):
            rand_cdag = generate_cdag_structure(gp["cluster_count"], seed=rep, density=.2)
            
            sample_dag_adj, var_names = generate_dag_compat_cdag(
                rand_cdag, gp["vars_per_clus"], seed=rep,   density_inner = 0.4, intra_keep_prob= .8,)                     

            partition = {
                "names": rand_cdag.clusters,
                "clusters": {clus: [i for i in var_names
                                    if i[0] == clus]
                              for clus in rand_cdag.clusters}
            }

            for n in SAMPLE_SIZES:
                row = run_once_oracle(
                    cluster_count=gp["cluster_count"],
                    vars_per_clus=gp["vars_per_clus"],
                    samp_n=n,
                    rand_cdag_adj=rand_cdag,
                    var_names = var_names,
                    sample_dag_adj=sample_dag_adj,
                    partition=partition
                )
                row["rep"] = rep
                out_rows.append(row)
                row.to_frame().T.to_csv(OUT_CSV, mode='a', header=not OUT_CSV.exists(), index=False)
                print(f"Saved row to {OUT_CSV}, file size: {OUT_CSV.stat().st_size} bytes")

    full_df = pd.DataFrame(out_rows)
    print("\n--- finished ---")

if __name__ == "__main__":
    # Example isolated run 
    from dataclasses import dataclass
    @dataclass
    class CDAG:
        graph_structure: np.ndarray  # shape (k, k)
        clusters: List[str]

        def is_valid_partition(self) -> bool:
            """Returns True if the cluster DAG is acyclic."""
            return _is_acyclic(self.graph_structure)
        
    sample_dag_adj = np.array([
        [ 0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0],
        [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  1,  0,  1],
        [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0],
        [-1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0, -1,  0,  0,  0,  0,  0,  0,  0,  0],
        [ 0,  0,  0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
        [ 0,  0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0],
        [ 0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
        [ 0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
        [-1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
        [ 0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0]
    ])

    rand_cdag_adj = CDAG(
        graph_structure=np.array([
            [ 0,  1,  0,  1],
            [-1,  0,  1,  0],
            [ 0, -1,  0,  0],
            [-1,  0,  0,  0],
        ]),
        clusters=['B', 'C', 'D', 'E']  # Need 6 cluster names
    )

    vars_per_clus = [2, 5, 4, 4]

    run_once_oracle(
        cluster_count=4,
        vars_per_clus=vars_per_clus,
        samp_n=100,
        rand_cdag_adj=rand_cdag_adj,
        var_names=['B2', 'B3', 'C1', 'C5', 'C7', 'C8', 'C13', 'D3', 'D7', 'D8', 'D10', 'E2', 'E6', 'E12', 'E15'],
        sample_dag_adj=sample_dag_adj,
        partition={"names": ["B", "C", "D", "E"], "clusters": {
            "B": ['B2', 'B3'], 
            "C": ['C1', 'C5', 'C7', 'C8', 'C13'], 
            "D": ['D3', 'D7', 'D8', 'D10'],
            "E": ['E2', 'E6', 'E12', 'E15']}
        }
    )

    #Run full simulations
    main()

