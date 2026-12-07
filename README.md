# remat-zero

**A zero-dependency, single-file C++20 arbitrary-DAG tensor rematerialization (activation checkpointing) solver — matches 12/12 exact Checkmate MILP optima and cuts compute by up to 94.4% vs DTR-Greedy in ≤1 second.**

![remat-zero v0.2 Compute Overhead Reduction](assets/benchmark.svg)

## What Problem Does This Solve?

Training large neural networks often runs out of GPU VRAM because intermediate activations must be saved from the forward pass until the backward pass. **Activation checkpointing (rematerialization)** drops selected tensors and recomputes them later to fit inside a strict memory budget $B$ while minimizing extra compute.

Exact MILP formulations (like Checkmate) blow up to 100k+ variables and require heavy commercial/MILP solvers, while online greedy heuristics (like DTR-Greedy) can incur 5×–27× compute overhead on complex branching graphs (UNet, Inception, MoE).

**`remat-zero`** solves arbitrary-DAG rematerialization in a single zero-dependency C++20 file using **Exact $k$-Tensor Joint Viterbi DP ($k=1,2,3$)** inside an **Iterated Exact-DP Large Neighborhood Search (LNS)** loop:

- **0 losses vs Exact Checkmate MILP (`HiGHS @ 10s`):** **5W – 12T – 0L** across all 17 MILP-feasible instances ($N = 16\text{–}42$), matching **12/12 (100%)** proven global optima and beating **5/5** MILP-timeout instances in **231–493 ms** (**20×–42× faster**, zero external solver).
- **17W – 0T – 0L vs DTR-Greedy at scale ($N = 122\text{–}402$, strict 1.0s budget):** Cuts compute overhead by **-32.6% to -94.4%** on real-topology MoE, Inception, UNet, ResNet, and Transformer forward+backward DAGs.
- **100% independently verified:** 42/42 feasible benchmark schedules verified by an independent exact simulator with 0 discrepancies.

## Quick Start

```bash
# Build (zero external dependencies)
make

# Run built-in test suite
make test

# Solve a DAG from stdin (0.5s budget, emit full checkpoint/recompute schedule)
./remat_zero --time 0.5 --seed 42 --schedule < graph.txt
```

### Input Format

```text
<N_nodes> <M_edges> <memory_budget_B>
<compute_0> <mem_0>
...
<compute_{N-1}> <mem_{N-1}>
<u_0> <v_0>
...
<u_{M-1}> <v_{M-1}>
```

Nodes `0..N-1` must be topologically ordered (`u < v` for every edge `u -> v`).

## Benchmark Highlights

### 1. Head-to-Head vs Exact Checkmate MILP (`HiGHS @ 10s`)
- **Exact global optima matched:** **12 / 12 (100%)** (`+0.00%` median and max gap)
- **MILP-timeout instances beaten:** **5 / 5 (100%)** (up to `-3.61%` on `UNet-42 60%`)
- **New feasible solve:** `UNet-42 45%` solved in `500 ms` where HiGHS-10s and DTR-Greedy returned `INFEAS`
- **Speedup:** **20×–42× faster** with zero MILP library dependency

### 2. Large Real-Topology ML Fwd+Bwd DAGs (`1.0s` strict cap)

| Graph | Nodes ($N$) | Budget | DTR-Greedy Overhead | **`remat-zero` v0.2 Overhead** | Compute Saved |
| --- | ---: | :---: | ---: | ---: | ---: |
| `Real-MoE8-FB` | 380 | 45% | 26.99× | **1.51×** | **-94.4%** |
| `Real-IncepDeep-FB` | 296 | 45% | 20.08× | **1.32×** | **-93.4%** |
| `Real-UNet10-FB` | 186 | 45% | 4.80× | **1.33×** | **-72.4%** |
| `UNet-154` | 154 | 60% | 2.31× | **1.01×** | **-56.1%** |
| `ResNet-302` | 302 | 45% | 2.08× | **1.17×** | **-44.0%** |
| `Transformer-402` | 402 | 45% | 1.68× | **1.13×** | **-32.6%** |

## How It Works

1. **Boundary-Only Exact Reduction:** Parameterizes schedules purely by boundary checkpoint bitsets $S_t$; each stage's minimal recomputation $R_t$, compute cost, and peak memory depend only on $(S_t, S_{t+1})$.
2. **Exact $k$-Tensor Joint Viterbi DP ($k \in \{1,2,3\}$):** Holding other tensors fixed, optimizing $k$ overlapping tensors across their entire joint lifetime reduces exactly to a $2^k$-state ($2/4/8$-state) shortest-path DP — eliminating tight-budget swap barriers.
3. **Zero-Allocation Wordwise Bitsets:** Uses 64-bit `std::countr_zero` bitset scanning and reusable scratch buffers to stay strictly within sub-second wall budgets.
4. **Iterated Exact-DP LNS:** Combines window/subspace ruin and penalty-relaxed tunneling with exact $k$-tensor Viterbi DP repair.

## Companion Repositories

- **[`asjames18/arenalab`](https://github.com/asjames18/arenalab)** — interactive ML memory arena & tensor-lifetime web studio
- **[`asjames18/minpeak`](https://github.com/asjames18/minpeak)** — exact & anytime minimum-peak-memory DAG scheduler
- **[`asjames18/fast-minimalloc`](https://github.com/asjames18/fast-minimalloc)** — 23.6× faster static memory arena packer
- **[`asjames18/egraph-lns`](https://github.com/asjames18/egraph-lns)** — zero-unsafe Rust e-graph DAG extractor

## Contributing

Contributions — PyTorch FX / ONNX graph exporters, new remat benchmarks, and DP optimizations — are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
