// remat-zero v0.2: Zero-Dependency C++20 Arbitrary-DAG Tensor Rematerialization Solver
// Solves static activation checkpointing under a strict memory budget B:
//   minimize sum_{t,i} c_i * R[t][i]
//   subject to peak_memory(stage t) <= B for all stages t = 0..N-1
//
// Core Algorithmic Architecture (v0.2):
//   1. Boundary-Only Exact Reduction: parameterize purely by boundary checkpoint bitsets S[t].
//      Each stage t's minimal recomputation R[t], compute cost, and exact peak memory depend
//      ONLY on (S[t], S[t+1]). Fast wordwise ctzll bitset scanning + zero-alloc scratch buffers.
//   2. Exact 1-Tensor Viterbi DP (2-state): globally optimizes tensor i's checkpointing across
//      all boundaries [i+1..last_use[i]] in O(L_i) stage evals.
//   3. Exact 2-Tensor Joint Viterbi DP (4-state): globally optimizes coupled (i, j) checkpointing
//      across their joint lifetime in O(16 * L_ij) stage evals — eliminates tight-budget swap barriers.
//   4. Exact 3-Tensor Joint Viterbi DP (8-state): targeted 3-way coupled optimization on overlapping
//      triples around bottleneck stages.
//   5. Multi-Start Portfolio + Iterated Exact-DP LNS + SA: combines constructive starts, SA/LNS
//      perturbation, and exact k-tensor Viterbi DP polishing.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct Bitset {
    std::vector<uint64_t> w;
    int nbits = 0;

    Bitset() = default;
    explicit Bitset(int n) : w((n + 63) / 64, 0ULL), nbits(n) {}

    inline void clear() { std::fill(w.begin(), w.end(), 0ULL); }
    inline bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline void reset(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
    inline void flip(int i) { w[i >> 6] ^= (1ULL << (i & 63)); }
    inline void assign_bit(int i, bool val) {
        if (val) set(i);
        else reset(i);
    }
    inline bool empty() const {
        for (uint64_t x : w) if (x) return false;
        return true;
    }
};

struct DAG {
    int n = 0;
    std::vector<int64_t> compute; // c_i >= 0
    std::vector<int64_t> mem;     // m_i >= 0
    std::vector<std::vector<int>> preds; // deps(i), all u < i
    std::vector<std::vector<int>> succs; // users(i), all v > i
    std::vector<int> last_use;           // max v in succs[i], or i if none
    std::vector<std::vector<int>> live_candidates; // for boundary t in 0..n, nodes i < t with last_use[i] >= t
    int64_t total_base_compute = 0;
};

struct StageEval {
    int64_t compute_cost = 0;
    int64_t peak_mem = 0;
};

struct SolverContext {
    const DAG& dag;
    int64_t budget = 0;
    // Reusable zero-allocation scratch buffers
    std::vector<uint8_t> in_R;
    std::vector<int> r_nodes;
    std::vector<int> rem_uses;
    std::vector<uint8_t> live;
    std::vector<int> touched_live;
    int nwords = 0;

    SolverContext(const DAG& d, int64_t b)
        : dag(d), budget(b), in_R(d.n, 0), rem_uses(d.n, 0), live(d.n, 0),
          nwords((d.n + 63) / 64) {
        r_nodes.reserve(d.n);
        touched_live.reserve(d.n);
    }

    // Exact evaluation of stage t given boundary sets S_t (entering stage t)
    // and S_next (leaving stage t, empty for t == n-1).
    StageEval eval_stage(int t, const Bitset& S_t, const Bitset& S_next) {
        r_nodes.clear();
        touched_live.clear();

        // Required at stage t: node t itself, plus any node in S_next \ S_t.
        in_R[t] = 1;
        r_nodes.push_back(t);

        if (t + 1 < dag.n) {
            for (int wi = 0; wi < nwords; ++wi) {
                uint64_t diff = S_next.w[wi] & ~S_t.w[wi];
                while (diff) {
                    int bit = std::countr_zero(diff);
                    int v = (wi << 6) + bit;
                    diff &= diff - 1;
                    if (!in_R[v]) {
                        in_R[v] = 1;
                        r_nodes.push_back(v);
                    }
                }
            }
        }

        // Backward BFS stopping at S_t
        for (size_t idx = 0; idx < r_nodes.size(); ++idx) {
            int v = r_nodes[idx];
            for (int u : dag.preds[v]) {
                if (!S_t.test(u) && !in_R[u]) {
                    in_R[u] = 1;
                    r_nodes.push_back(u);
                }
            }
        }

        // Sort r_nodes in ascending topological order (skip when size <= 1)
        if (r_nodes.size() > 1) {
            std::sort(r_nodes.begin(), r_nodes.end());
        }

        // Compute cost & remaining-use counts within stage t
        int64_t comp = 0;
        for (int v : r_nodes) {
            comp += dag.compute[v];
            for (int u : dag.preds[v]) {
                rem_uses[u]++;
            }
        }

        // Initial live set at start of stage t is S_t (fast wordwise bit scan)
        int64_t cur_mem = 0;
        for (int wi = 0; wi < nwords; ++wi) {
            uint64_t bits = S_t.w[wi];
            while (bits) {
                int bit = std::countr_zero(bits);
                int i = (wi << 6) + bit;
                bits &= bits - 1;
                live[i] = 1;
                touched_live.push_back(i);
                cur_mem += dag.mem[i];
            }
        }
        int64_t peak_mem = cur_mem;

        // Free any tensor in S_t that is neither used in stage t nor kept in S_next
        bool has_next = (t + 1 < dag.n);
        for (int i : touched_live) {
            if (!(has_next && S_next.test(i)) && rem_uses[i] == 0) {
                live[i] = 0;
                cur_mem -= dag.mem[i];
            }
        }

        // Execute nodes in r_nodes in topological order
        for (int k : r_nodes) {
            if (!live[k]) {
                live[k] = 1;
                touched_live.push_back(k);
                cur_mem += dag.mem[k];
                if (cur_mem > peak_mem) peak_mem = cur_mem;
            }
            for (int u : dag.preds[k]) {
                if (--rem_uses[u] == 0 && live[u]) {
                    if (!(has_next && S_next.test(u))) {
                        live[u] = 0;
                        cur_mem -= dag.mem[u];
                    }
                }
            }
            if (rem_uses[k] == 0 && live[k]) {
                if (!(has_next && S_next.test(k))) {
                    live[k] = 0;
                    cur_mem -= dag.mem[k];
                }
            }
        }

        // Clean up scratch arrays
        for (int v : r_nodes) {
            in_R[v] = 0;
            rem_uses[v] = 0;
        }
        for (int i : touched_live) {
            live[i] = 0;
            rem_uses[i] = 0;
        }

        return {comp, peak_mem};
    }

    // Reconstruct R[t] vector for final output
    std::vector<int> get_R(int t, const Bitset& S_t, const Bitset& S_next) {
        r_nodes.clear();
        in_R[t] = 1;
        r_nodes.push_back(t);
        if (t + 1 < dag.n) {
            for (int wi = 0; wi < nwords; ++wi) {
                uint64_t diff = S_next.w[wi] & ~S_t.w[wi];
                while (diff) {
                    int bit = std::countr_zero(diff);
                    int v = (wi << 6) + bit;
                    diff &= diff - 1;
                    if (!in_R[v]) {
                        in_R[v] = 1;
                        r_nodes.push_back(v);
                    }
                }
            }
        }
        for (size_t idx = 0; idx < r_nodes.size(); ++idx) {
            int v = r_nodes[idx];
            for (int u : dag.preds[v]) {
                if (!S_t.test(u) && !in_R[u]) {
                    in_R[u] = 1;
                    r_nodes.push_back(u);
                }
            }
        }
        std::sort(r_nodes.begin(), r_nodes.end());
        std::vector<int> out = r_nodes;
        for (int v : r_nodes) in_R[v] = 0;
        return out;
    }
};

struct State {
    std::vector<Bitset> S;       // S[0..n], with S[0] = empty, S[n] = empty
    std::vector<StageEval> ev;   // ev[0..n-1]
    int64_t total_compute = 0;
    int64_t total_violation = 0; // sum_t max(0, peak_t - budget)
    int64_t max_peak = 0;

    void full_eval(SolverContext& ctx) {
        int n = ctx.dag.n;
        ev.resize(n);
        total_compute = 0;
        total_violation = 0;
        max_peak = 0;
        for (int t = 0; t < n; ++t) {
            ev[t] = ctx.eval_stage(t, S[t], S[t + 1]);
            total_compute += ev[t].compute_cost;
            if (ev[t].peak_mem > ctx.budget) total_violation += (ev[t].peak_mem - ctx.budget);
            if (ev[t].peak_mem > max_peak) max_peak = ev[t].peak_mem;
        }
    }

    // Incremental update after modifying S[b] (1 <= b <= n-1): only stages b-1 and b change!
    void update_boundary(SolverContext& ctx, int b) {
        for (int t : {b - 1, b}) {
            total_compute -= ev[t].compute_cost;
            if (ev[t].peak_mem > ctx.budget) total_violation -= (ev[t].peak_mem - ctx.budget);
            ev[t] = ctx.eval_stage(t, S[t], S[t + 1]);
            total_compute += ev[t].compute_cost;
            if (ev[t].peak_mem > ctx.budget) total_violation += (ev[t].peak_mem - ctx.budget);
        }
    }

    // Update a contiguous range of stages [t_lo, t_hi] inclusive
    void update_stages(SolverContext& ctx, int t_lo, int t_hi) {
        t_lo = std::max(0, t_lo);
        t_hi = std::min(ctx.dag.n - 1, t_hi);
        for (int t = t_lo; t <= t_hi; ++t) {
            total_compute -= ev[t].compute_cost;
            if (ev[t].peak_mem > ctx.budget) total_violation -= (ev[t].peak_mem - ctx.budget);
            ev[t] = ctx.eval_stage(t, S[t], S[t + 1]);
            total_compute += ev[t].compute_cost;
            if (ev[t].peak_mem > ctx.budget) total_violation += (ev[t].peak_mem - ctx.budget);
        }
    }

    void recompute_max_peak() {
        max_peak = 0;
        for (const auto& e : ev) if (e.peak_mem > max_peak) max_peak = e.peak_mem;
    }
};

static inline bool is_strictly_better(const State& a, const State& b) {
    if ((a.total_violation == 0) != (b.total_violation == 0))
        return a.total_violation == 0;
    if (a.total_violation != b.total_violation)
        return a.total_violation < b.total_violation;
    return a.total_compute < b.total_compute;
}

// ============================================================================
// EXACT k-TENSOR VITERBI DP OPERATORS (k = 1, 2, 3)
// ============================================================================
// Given a set of k tensors `nodes` (1 <= k <= 3) and a penalty weight `pen_w`
// (or strict lexicographic mode when `lex_mode == true`: minimize (violation, compute)),
// finds the GLOBALLY OPTIMAL assignment of S[b][nodes[m]] across all boundaries b
// in [b_lo..b_hi], holding all other tensors fixed.
//
// Because stage t's cost and violation depend ONLY on (S[t], S[t+1]), this is an
// exact shortest-path DP on a layered DAG of width <= 2^k (2, 4, or 8 states).

struct DPCost {
    int64_t viol = 0;
    int64_t comp = 0;
    double weighted = 0.0;
};

static inline bool dp_less(const DPCost& a, const DPCost& b, bool lex_mode) {
    if (lex_mode) {
        if (a.viol != b.viol) return a.viol < b.viol;
        return a.comp < b.comp;
    }
    return a.weighted < b.weighted - 1e-9;
}

static bool exact_ktensor_dp(
    SolverContext& ctx,
    State& st,
    const int* nodes,
    int k,
    bool lex_mode,
    double pen_w,
    int clamp_lo = 1,
    int clamp_hi = -1
) {
    int n = ctx.dag.n;
    if (clamp_hi < 0) clamp_hi = n - 1;

    // Determine active boundary span [b_lo, b_hi] across the k tensors
    int b_lo = n, b_hi = 0;
    int node_lo[3], node_hi[3];
    for (int m = 0; m < k; ++m) {
        int u = nodes[m];
        node_lo[m] = u + 1;
        node_hi[m] = ctx.dag.last_use[u];
        if (node_lo[m] <= node_hi[m]) {
            b_lo = std::min(b_lo, node_lo[m]);
            b_hi = std::max(b_hi, node_hi[m]);
        }
    }
    b_lo = std::max(b_lo, clamp_lo);
    b_hi = std::min(b_hi, clamp_hi);
    if (b_lo > b_hi) return false;

    const int L = b_hi - b_lo + 1; // number of boundaries in [b_lo..b_hi]
    const int SMAX = 1 << k;

    // Valid bitmask at each boundary b in [b_lo-1 .. b_hi+1]
    // Boundaries b_lo-1 and b_hi+1 are fixed to their current state in `st`.
    auto get_cur_mask = [&](int b) -> int {
        int mask = 0;
        if (b >= 1 && b < n) {
            for (int m = 0; m < k; ++m) {
                if (st.S[b].test(nodes[m])) mask |= (1 << m);
            }
        }
        return mask;
    };

    // Allowed mask at boundary b in [b_lo..b_hi]: bit m allowed iff b in [node_lo[m], node_hi[m]]
    std::vector<int> allowed(L, 0);
    std::vector<int> orig_mask(L, 0);
    for (int idx = 0; idx < L; ++idx) {
        int b = b_lo + idx;
        int am = 0;
        for (int m = 0; m < k; ++m) {
            if (b >= node_lo[m] && b <= node_hi[m]) am |= (1 << m);
        }
        allowed[idx] = am;
        orig_mask[idx] = get_cur_mask(b);
    }

    int fixed_left_mask = get_cur_mask(b_lo - 1);
    int fixed_right_mask = get_cur_mask(b_hi + 1);

    // Current cost of stages [b_lo-1 .. b_hi]
    DPCost orig_cost{0, 0, 0.0};
    for (int t = b_lo - 1; t <= b_hi; ++t) {
        int64_t v = std::max<int64_t>(0, st.ev[t].peak_mem - ctx.budget);
        int64_t c = st.ev[t].compute_cost;
        orig_cost.viol += v;
        orig_cost.comp += c;
        orig_cost.weighted += (double)c + pen_w * (double)v;
    }

    const int64_t INF64 = std::numeric_limits<int64_t>::max() / 4;
    const double INFD = 1e30;

    // DP tables: dp[idx][mask] = min cost over stages [b_lo-1 .. b_lo+idx-1] ending with mask at boundary b_lo+idx
    std::vector<DPCost> dp_prev(SMAX, {INF64, INF64, INFD});
    std::vector<DPCost> dp_cur(SMAX, {INF64, INF64, INFD});
    std::vector<int8_t> parent(L * SMAX, -1);

    auto apply_mask = [&](Bitset& bs, int mask) {
        for (int m = 0; m < k; ++m) {
            bs.assign_bit(nodes[m], (mask >> m) & 1);
        }
    };

    // Stage t = b_lo - 1: transitions from fixed_left_mask at b_lo-1 to mask at b_lo
    {
        int t = b_lo - 1;
        int am = allowed[0];
        for (int m_next = 0; m_next < SMAX; ++m_next) {
            if ((m_next & ~am) != 0) continue;
            apply_mask(st.S[b_lo], m_next);
            StageEval e = ctx.eval_stage(t, st.S[t], st.S[b_lo]);
            int64_t v = std::max<int64_t>(0, e.peak_mem - ctx.budget);
            dp_prev[m_next] = {v, e.compute_cost, (double)e.compute_cost + pen_w * (double)v};
        }
        apply_mask(st.S[b_lo], orig_mask[0]);
    }

    // Internal stages t = b_lo .. b_hi - 1
    for (int idx = 0; idx < L - 1; ++idx) {
        int b = b_lo + idx;
        int am_cur = allowed[idx];
        int am_next = allowed[idx + 1];
        for (int m = 0; m < SMAX; ++m) dp_cur[m] = {INF64, INF64, INFD};

        for (int m_cur = 0; m_cur < SMAX; ++m_cur) {
            if ((m_cur & ~am_cur) != 0 || dp_prev[m_cur].viol >= INF64) continue;
            apply_mask(st.S[b], m_cur);
            for (int m_next = 0; m_next < SMAX; ++m_next) {
                if ((m_next & ~am_next) != 0) continue;
                apply_mask(st.S[b + 1], m_next);
                StageEval e = ctx.eval_stage(b, st.S[b], st.S[b + 1]);
                int64_t v = std::max<int64_t>(0, e.peak_mem - ctx.budget);
                DPCost cand{
                    dp_prev[m_cur].viol + v,
                    dp_prev[m_cur].comp + e.compute_cost,
                    dp_prev[m_cur].weighted + (double)e.compute_cost + pen_w * (double)v
                };
                if (dp_less(cand, dp_cur[m_next], lex_mode)) {
                    dp_cur[m_next] = cand;
                    parent[(idx + 1) * SMAX + m_next] = (int8_t)m_cur;
                }
            }
        }
        // Restore S[b] and S[b+1]
        apply_mask(st.S[b], orig_mask[idx]);
        apply_mask(st.S[b + 1], orig_mask[idx + 1]);
        std::swap(dp_prev, dp_cur);
    }

    // Final stage t = b_hi: transitions from m_last at b_hi to fixed_right_mask at b_hi+1
    DPCost best_total{INF64, INF64, INFD};
    int best_last_mask = -1;
    {
        int am_last = allowed[L - 1];
        for (int m_last = 0; m_last < SMAX; ++m_last) {
            if ((m_last & ~am_last) != 0 || dp_prev[m_last].viol >= INF64) continue;
            apply_mask(st.S[b_hi], m_last);
            StageEval e = ctx.eval_stage(b_hi, st.S[b_hi], st.S[b_hi + 1]);
            int64_t v = std::max<int64_t>(0, e.peak_mem - ctx.budget);
            DPCost cand{
                dp_prev[m_last].viol + v,
                dp_prev[m_last].comp + e.compute_cost,
                dp_prev[m_last].weighted + (double)e.compute_cost + pen_w * (double)v
            };
            if (dp_less(cand, best_total, lex_mode)) {
                best_total = cand;
                best_last_mask = m_last;
            }
        }
        apply_mask(st.S[b_hi], orig_mask[L - 1]);
    }
    (void)fixed_left_mask;
    (void)fixed_right_mask;

    if (best_last_mask < 0 || !dp_less(best_total, orig_cost, lex_mode)) {
        return false;
    }

    // Backtrack and apply winning masks
    int cur_m = best_last_mask;
    bool any_diff = false;
    for (int idx = L - 1; idx >= 0; --idx) {
        if (cur_m != orig_mask[idx]) any_diff = true;
        apply_mask(st.S[b_lo + idx], cur_m);
        if (idx > 0) cur_m = parent[idx * SMAX + cur_m];
    }
    if (!any_diff) return false;

    st.update_stages(ctx, b_lo - 1, b_hi);
    return true;
}

// ============================================================================
// CONSTRUCTIVE PORTFOLIO
// ============================================================================

// Heuristic 1: Start from full checkpointing, greedily evict tensors from violating stages
static State build_greedy_evict(SolverContext& ctx, bool span_mode) {
    int n = ctx.dag.n;
    State st;
    st.S.assign(n + 1, Bitset(n));
    for (int t = 1; t < n; ++t) {
        for (int i : ctx.dag.live_candidates[t]) st.S[t].set(i);
    }
    st.full_eval(ctx);

    int max_iters = std::min(n * n * 2, 50000);
    for (int iter = 0; iter < max_iters && st.total_violation > 0; ++iter) {
        int worst_t = -1;
        int64_t worst_over = 0;
        for (int t = 0; t < n; ++t) {
            int64_t over = st.ev[t].peak_mem - ctx.budget;
            if (over > worst_over) {
                worst_over = over;
                worst_t = t;
            }
        }
        if (worst_t < 0) break;

        int best_b = -1, best_i = -1;
        double best_score = 1e30;

        auto try_boundary = [&](int b) {
            if (b <= 0 || b >= n) return;
            for (int i : ctx.dag.live_candidates[b]) {
                if (!st.S[b].test(i)) continue;
                int64_t old_v = st.total_violation;
                int64_t old_c = st.total_compute;
                st.S[b].reset(i);
                st.update_boundary(ctx, b);
                int64_t dv = st.total_violation - old_v;
                int64_t dc = st.total_compute - old_c;
                st.S[b].set(i);
                st.update_boundary(ctx, b);

                if (dv < 0) {
                    double score = (double)(dc + 1) / (double)(-dv);
                    if (score < best_score) {
                        best_score = score;
                        best_b = b;
                        best_i = i;
                    }
                }
            }
        };

        try_boundary(worst_t);
        try_boundary(worst_t + 1);

        if (best_b < 0) {
            int64_t max_m = -1;
            for (int b : {worst_t, worst_t + 1}) {
                if (b <= 0 || b >= n) continue;
                for (int i : ctx.dag.live_candidates[b]) {
                    if (st.S[b].test(i) && ctx.dag.mem[i] > max_m) {
                        max_m = ctx.dag.mem[i];
                        best_b = b;
                        best_i = i;
                    }
                }
            }
            if (best_b < 0) break;
        }

        if (span_mode) {
            st.S[best_b].reset(best_i);
            st.update_boundary(ctx, best_b);
            for (int b = best_b + 1; b < n && best_i < b && ctx.dag.last_use[best_i] >= b; ++b) {
                if (!st.S[b].test(best_i)) break;
                int64_t old_v = st.total_violation;
                st.S[b].reset(best_i);
                st.update_boundary(ctx, b);
                if (st.total_violation >= old_v) {
                    st.S[b].set(best_i);
                    st.update_boundary(ctx, b);
                    break;
                }
            }
        } else {
            st.S[best_b].reset(best_i);
            st.update_boundary(ctx, best_b);
        }
    }
    st.recompute_max_peak();
    return st;
}

// Heuristic 2: Start from empty checkpoints, run Exact 1-Tensor Viterbi DP in decreasing compute/mem order
static State build_from_empty_dp(SolverContext& ctx) {
    int n = ctx.dag.n;
    State st;
    st.S.assign(n + 1, Bitset(n));
    st.full_eval(ctx);

    std::vector<int> order;
    for (int i = 0; i < n; ++i) {
        if (ctx.dag.last_use[i] >= i + 1) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        double ra = (double)(ctx.dag.compute[a] * std::max<size_t>(1, ctx.dag.succs[a].size())) /
                    (double)(ctx.dag.mem[a] + 1);
        double rb = (double)(ctx.dag.compute[b] * std::max<size_t>(1, ctx.dag.succs[b].size())) /
                    (double)(ctx.dag.mem[b] + 1);
        return ra > rb;
    });

    for (int round = 0; round < 3; ++round) {
        bool changed = false;
        for (int i : order) {
            if (exact_ktensor_dp(ctx, st, &i, 1, true, 0.0)) changed = true;
        }
        if (!changed) break;
    }
    st.recompute_max_peak();
    return st;
}

// Heuristic 3: DTR-style forward sweep
static State build_forward_dtr(SolverContext& ctx) {
    int n = ctx.dag.n;
    State st;
    st.S.assign(n + 1, Bitset(n));
    for (int t = 0; t < n - 1; ++t) {
        for (int i : ctx.dag.live_candidates[t + 1]) {
            if (i == t || st.S[t].test(i)) st.S[t + 1].set(i);
        }
        while (true) {
            StageEval ev = ctx.eval_stage(t, st.S[t], st.S[t + 1]);
            if (ev.peak_mem <= ctx.budget) break;
            int best_i = -1;
            double best_score = 1e30;
            for (int i : ctx.dag.live_candidates[t + 1]) {
                if (!st.S[t + 1].test(i)) continue;
                int future_uses = 0;
                for (int v : ctx.dag.succs[i]) if (v >= t + 1) future_uses++;
                double score = (double)(ctx.dag.compute[i] + 1) /
                               (double)(ctx.dag.mem[i] * std::max(1, future_uses) + 1);
                if (score < best_score) {
                    best_score = score;
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            st.S[t + 1].reset(best_i);
        }
    }
    st.full_eval(ctx);
    return st;
}

// Heuristic 4: Full-start exact 1-tensor DP descent (reverse topological order)
static State build_full_dp(SolverContext& ctx) {
    int n = ctx.dag.n;
    State st;
    st.S.assign(n + 1, Bitset(n));
    for (int t = 1; t < n; ++t) {
        for (int i : ctx.dag.live_candidates[t]) st.S[t].set(i);
    }
    st.full_eval(ctx);

    std::vector<int> order;
    for (int i = 0; i < n; ++i) {
        if (ctx.dag.last_use[i] >= i + 1) order.push_back(i);
    }
    // Evict cheapest-compute / largest-mem first
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        double ra = (double)(ctx.dag.compute[a] + 1) / (double)(ctx.dag.mem[a] + 1);
        double rb = (double)(ctx.dag.compute[b] + 1) / (double)(ctx.dag.mem[b] + 1);
        return ra < rb;
    });
    for (int round = 0; round < 3; ++round) {
        bool changed = false;
        for (int i : order) {
            if (exact_ktensor_dp(ctx, st, &i, 1, true, 0.0)) changed = true;
        }
        if (!changed) break;
    }
    st.recompute_max_peak();
    return st;
}

// ============================================================================
// PHASE 2: ITERATED EXACT-DP + COUPLED SPAN-SWAP + LNS + SA OPTIMIZER
// ============================================================================

static State optimize_v2(
    SolverContext& ctx,
    State cur,
    double time_limit_s,
    uint64_t seed
) {
    int n = ctx.dag.n;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);

    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    State best = cur;
    bool have_feasible = (best.total_violation == 0);

    std::vector<int> span_nodes;
    for (int i = 0; i < n; ++i) {
        if (ctx.dag.last_use[i] >= i + 1) span_nodes.push_back(i);
    }
    if (span_nodes.empty()) return best;

    // Precompute overlapping tensor pairs for Exact 2-Tensor Viterbi DP
    // Two tensors (i, j) overlap if their live boundary intervals [i+1, last_use[i]] intersect
    std::vector<std::vector<int>> overlap_adj(n);
    std::vector<std::pair<int, int>> all_overlap_pairs;
    for (size_t a = 0; a < span_nodes.size(); ++a) {
        int i = span_nodes[a];
        int lo_i = i + 1, hi_i = ctx.dag.last_use[i];
        for (size_t b = a + 1; b < span_nodes.size(); ++b) {
            int j = span_nodes[b];
            int lo_j = j + 1, hi_j = ctx.dag.last_use[j];
            if (std::max(lo_i, lo_j) <= std::min(hi_i, hi_j)) {
                overlap_adj[i].push_back(j);
                overlap_adj[j].push_back(i);
                if (all_overlap_pairs.size() < 40000) {
                    all_overlap_pairs.emplace_back(i, j);
                }
            }
        }
    }

    int64_t no_improve = 0;
    auto maybe_record_best = [&](const State& s) {
        if (s.total_violation == 0) {
            if (!have_feasible || s.total_compute < best.total_compute) {
                best = s;
                have_feasible = true;
                no_improve = 0;
            }
        } else if (!have_feasible) {
            if (s.total_violation < best.total_violation ||
                (s.total_violation == best.total_violation && s.total_compute < best.total_compute)) {
                best = s;
                no_improve = 0;
            }
        }
    };

    // Exact 1-Tensor + 2-Tensor Viterbi DP Local Search Polish
    auto dp_polish = [&](State& s, double max_time_s, bool include_pairs, bool include_triples) {
        // Pass 1: Exhaustive 1-Tensor Exact Viterbi DP
        for (int round = 0; round < 4 && elapsed() < max_time_s; ++round) {
            bool changed = false;
            std::vector<int> ord = span_nodes;
            if (round > 0) std::shuffle(ord.begin(), ord.end(), rng);
            for (int i : ord) {
                if (elapsed() >= max_time_s) break;
                if (exact_ktensor_dp(ctx, s, &i, 1, true, 0.0)) {
                    changed = true;
                    maybe_record_best(s);
                }
            }
            if (!changed) break;
        }

        // Pass 2: Exact 2-Tensor Joint Viterbi DP
        if (include_pairs && !all_overlap_pairs.empty() && elapsed() < max_time_s) {
            int max_pair_checks = (n <= 45) ? (int)all_overlap_pairs.size() : std::min<int>(250, (int)all_overlap_pairs.size());
            std::vector<int> pidx(all_overlap_pairs.size());
            std::iota(pidx.begin(), pidx.end(), 0);
            std::shuffle(pidx.begin(), pidx.end(), rng);

            int passes = (n <= 32) ? 2 : 1;
            for (int pass = 0; pass < passes && elapsed() < max_time_s; ++pass) {
                bool changed = false;
                for (int k = 0; k < max_pair_checks && elapsed() < max_time_s; ++k) {
                    auto [i, j] = all_overlap_pairs[pidx[k]];
                    int pair_nodes[2] = {i, j};
                    // For large N, bound the DP window to the overlapping span +/- 8 boundaries
                    int clo = 1, chi = n - 1;
                    if (n > 80) {
                        int ov_lo = std::max(i + 1, j + 1);
                        int ov_hi = std::min(ctx.dag.last_use[i], ctx.dag.last_use[j]);
                        clo = std::max(1, ov_lo - 8);
                        chi = std::min(n - 1, ov_hi + 8);
                    }
                    if (exact_ktensor_dp(ctx, s, pair_nodes, 2, true, 0.0, clo, chi)) {
                        changed = true;
                        maybe_record_best(s);
                    }
                }
                if (!changed) break;
                // Re-polish 1-tensor after pair improvements
                for (int i : span_nodes) {
                    if (elapsed() >= max_time_s) break;
                    if (exact_ktensor_dp(ctx, s, &i, 1, true, 0.0)) maybe_record_best(s);
                }
            }
        }

        // Pass 3: Targeted Exact 3-Tensor Joint Viterbi DP around tight/expensive stages
        if (include_triples && n <= 64 && elapsed() < max_time_s) {
            // Find stages with highest recomputation cost or tightest memory
            std::vector<int> hot_stages;
            for (int t = 1; t < n; ++t) {
                if (s.ev[t].compute_cost > ctx.dag.compute[t] || s.ev[t].peak_mem * 10 >= ctx.budget * 9) {
                    hot_stages.push_back(t);
                }
            }
            if (!hot_stages.empty()) {
                int attempts = std::min<int>(80, (int)hot_stages.size() * 6);
                for (int a = 0; a < attempts && elapsed() < max_time_s; ++a) {
                    int b = hot_stages[rng() % hot_stages.size()];
                    const auto& cands = ctx.dag.live_candidates[b];
                    if (cands.size() < 3) continue;
                    // Pick 3 distinct candidates at boundary b (mix of active & inactive if possible)
                    int i1 = cands[rng() % cands.size()];
                    int i2 = cands[rng() % cands.size()];
                    int i3 = cands[rng() % cands.size()];
                    if (i1 == i2 || i1 == i3 || i2 == i3) continue;
                    int tri[3] = {i1, i2, i3};
                    int clo = std::max(1, b - 10);
                    int chi = std::min(n - 1, b + 10);
                    if (exact_ktensor_dp(ctx, s, tri, 3, true, 0.0, clo, chi)) {
                        maybe_record_best(s);
                    }
                }
            }
        }
    };

    // Initial deep exact DP polish (use up to 35% of time budget)
    dp_polish(cur, time_limit_s * 0.35, true, (n <= 45));
    maybe_record_best(cur);

    // Phase 2B: Iterated Exact-DP LNS (Ruin-and-Recreate + Adaptive SA Perturbation + Exact k-Tensor DP)
    double penalty_w = std::max(10.0, (double)ctx.dag.total_base_compute * 5.0 / std::max<int64_t>(1, ctx.budget));

    while (elapsed() < time_limit_s * 0.92) {
        no_improve++;

        // Start perturbation from cur (or restart from best if stuck)
        if (no_improve > 12 && have_feasible) {
            cur = best;
            no_improve = 0;
        }

        State trial = cur;
        int mode = rng() % 100;

        if (mode < 40) {
            // Perturbation A: Window Ruin + Exact 1-Tensor & 2-Tensor DP Repair
            int wlen = std::max(2, std::min(n - 2, 3 + (int)(rng() % std::max(3, n / 4))));
            int b_start = 1 + (int)(rng() % std::max(1, n - 1 - wlen + 1));
            int b_end = std::min(n - 1, b_start + wlen - 1);

            // Collect tensors active in this window
            std::vector<int> win_tensors;
            std::vector<uint8_t> seen(n, 0);
            int drop_pct = 35 + (int)(rng() % 45); // 35%..79%
            for (int b = b_start; b <= b_end; ++b) {
                for (int i : ctx.dag.live_candidates[b]) {
                    if (!seen[i]) {
                        seen[i] = 1;
                        win_tensors.push_back(i);
                    }
                    if (trial.S[b].test(i) && (int)(rng() % 100) < drop_pct) {
                        trial.S[b].reset(i);
                    }
                }
            }
            trial.update_stages(ctx, b_start - 1, b_end);

            // Repair with shuffled Exact 1-Tensor DP
            std::shuffle(win_tensors.begin(), win_tensors.end(), rng);
            for (int i : win_tensors) {
                if (elapsed() >= time_limit_s * 0.92) break;
                exact_ktensor_dp(ctx, trial, &i, 1, true, 0.0);
            }
            // Follow with targeted 2-Tensor DP among window tensors
            int pair_budget = std::min<int>(40, (int)win_tensors.size() * 2);
            for (int p = 0; p < pair_budget && win_tensors.size() >= 2 && elapsed() < time_limit_s * 0.92; ++p) {
                int i = win_tensors[rng() % win_tensors.size()];
                int j = win_tensors[rng() % win_tensors.size()];
                if (i == j) continue;
                int pair_nodes[2] = {i, j};
                int clo = (n > 80) ? std::max(1, b_start - 6) : 1;
                int chi = (n > 80) ? std::min(n - 1, b_end + 6) : n - 1;
                exact_ktensor_dp(ctx, trial, pair_nodes, 2, true, 0.0, clo, chi);
            }
        } else if (mode < 75) {
            // Perturbation B: Tensor-Subspace Ruin (evict 2..5 overlapping tensors completely, then Exact DP repair)
            int seed_u = span_nodes[rng() % span_nodes.size()];
            std::vector<int> group = {seed_u};
            if (!overlap_adj[seed_u].empty()) {
                int extra = 1 + (int)(rng() % std::min<size_t>(4, overlap_adj[seed_u].size()));
                for (int k = 0; k < extra; ++k) {
                    int v = overlap_adj[seed_u][rng() % overlap_adj[seed_u].size()];
                    if (std::find(group.begin(), group.end(), v) == group.end()) group.push_back(v);
                }
            }
            int min_b = n, max_b = 0;
            for (int u : group) {
                int lo = u + 1, hi = ctx.dag.last_use[u];
                min_b = std::min(min_b, lo);
                max_b = std::max(max_b, hi);
                bool flip_to = (rng() % 3 == 0); // usually evict, sometimes force-add
                for (int b = lo; b <= hi; ++b) trial.S[b].assign_bit(u, flip_to);
            }
            trial.update_stages(ctx, min_b - 1, max_b);

            // Repair: first optimize neighbors of group, then group itself in shuffled order
            std::vector<int> repair_list;
            std::vector<uint8_t> seen(n, 0);
            for (int u : group) {
                for (int v : overlap_adj[u]) {
                    if (!seen[v] && std::find(group.begin(), group.end(), v) == group.end()) {
                        seen[v] = 1;
                        repair_list.push_back(v);
                    }
                }
            }
            std::shuffle(repair_list.begin(), repair_list.end(), rng);
            int max_nbrs = std::min<int>((int)repair_list.size(), 25);
            for (int k = 0; k < max_nbrs && elapsed() < time_limit_s * 0.92; ++k) {
                exact_ktensor_dp(ctx, trial, &repair_list[k], 1, true, 0.0);
            }
            std::shuffle(group.begin(), group.end(), rng);
            for (int u : group) {
                if (elapsed() >= time_limit_s * 0.92) break;
                exact_ktensor_dp(ctx, trial, &u, 1, true, 0.0);
            }
            // Exact 2-tensor or 3-tensor DP on the group if small
            if (group.size() == 2 && elapsed() < time_limit_s * 0.92) {
                int p2[2] = {group[0], group[1]};
                int clo = (n > 80) ? std::max(1, min_b - 6) : 1;
                int chi = (n > 80) ? std::min(n - 1, max_b + 6) : n - 1;
                exact_ktensor_dp(ctx, trial, p2, 2, true, 0.0, clo, chi);
            } else if (group.size() >= 3 && n <= 64 && elapsed() < time_limit_s * 0.92) {
                int p3[3] = {group[0], group[1], group[2]};
                int clo = std::max(1, min_b);
                int chi = std::min(n - 1, max_b);
                if (chi - clo <= 28) {
                    exact_ktensor_dp(ctx, trial, p3, 3, true, 0.0, clo, chi);
                }
            }
        } else {
            // Perturbation C: Penalty-relaxed Exact 2-Tensor DP burst (allows temporary violation to tunnel through tight budgets)
            double soft_pen = penalty_w * (0.2 + 0.8 * std::uniform_real_distribution<double>(0.0, 1.0)(rng));
            int bursts = std::min<int>(15, (int)all_overlap_pairs.size());
            for (int k = 0; k < bursts && !all_overlap_pairs.empty() && elapsed() < time_limit_s * 0.92; ++k) {
                auto [i, j] = all_overlap_pairs[rng() % all_overlap_pairs.size()];
                int p2[2] = {i, j};
                int clo = 1, chi = n - 1;
                if (n > 80) {
                    int ov_lo = std::max(i + 1, j + 1);
                    int ov_hi = std::min(ctx.dag.last_use[i], ctx.dag.last_use[j]);
                    clo = std::max(1, ov_lo - 6);
                    chi = std::min(n - 1, ov_hi + 6);
                }
                exact_ktensor_dp(ctx, trial, p2, 2, false, soft_pen, clo, chi);
            }
            // Repair feasibility strictly via 1-tensor DP
            std::vector<int> ord = span_nodes;
            std::shuffle(ord.begin(), ord.end(), rng);
            for (int i : ord) {
                if (elapsed() >= time_limit_s * 0.92) break;
                exact_ktensor_dp(ctx, trial, &i, 1, true, 0.0);
            }
        }

        maybe_record_best(trial);

        // Acceptance criterion (Simulated Annealing over LNS macro-moves)
        double frac = std::min(1.0, elapsed() / std::max(1e-6, time_limit_s));
        double T = std::max(0.5, (double)ctx.dag.total_base_compute * 0.03 * std::pow(0.02, frac));
        double cur_val = (double)cur.total_compute + penalty_w * (double)cur.total_violation;
        double tri_val = (double)trial.total_compute + penalty_w * (double)trial.total_violation;
        double delta = tri_val - cur_val;

        if (is_strictly_better(trial, cur) ||
            (trial.total_violation == 0 && delta <= 0.0) ||
            (delta > 0.0 && std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-delta / T))) {
            cur = std::move(trial);
        }

        if (cur.total_violation > 0) penalty_w = std::min(penalty_w * 1.15, 1e12);
        else if (have_feasible) penalty_w = std::max(penalty_w * 0.97, 10.0);
    }

    // Final exact DP polish on best in the remaining ~8% of budget
    if (have_feasible && elapsed() < time_limit_s) {
        dp_polish(best, time_limit_s, true, (n <= 64));
    }
    best.recompute_max_peak();
    return best;
}

// ============================================================================
// I/O & CLI
// ============================================================================

static DAG read_dag(std::istream& in, int64_t& budget_out) {
    DAG dag;
    int m = 0;
    if (!(in >> dag.n >> m >> budget_out)) {
        std::cerr << "Failed to parse header (N M B)\n";
        std::exit(1);
    }
    dag.compute.resize(dag.n);
    dag.mem.resize(dag.n);
    dag.preds.assign(dag.n, {});
    dag.succs.assign(dag.n, {});
    dag.last_use.resize(dag.n);
    for (int i = 0; i < dag.n; ++i) {
        in >> dag.compute[i] >> dag.mem[i];
        dag.total_base_compute += dag.compute[i];
        dag.last_use[i] = i;
    }
    for (int e = 0; e < m; ++e) {
        int u, v;
        in >> u >> v;
        if (u < 0 || v <= u || v >= dag.n) {
            std::cerr << "Invalid topological edge: " << u << " -> " << v << "\n";
            std::exit(1);
        }
        dag.preds[v].push_back(u);
        dag.succs[u].push_back(v);
        if (v > dag.last_use[u]) dag.last_use[u] = v;
    }
    for (int i = 0; i < dag.n; ++i) {
        std::sort(dag.preds[i].begin(), dag.preds[i].end());
        dag.preds[i].erase(std::unique(dag.preds[i].begin(), dag.preds[i].end()), dag.preds[i].end());
        std::sort(dag.succs[i].begin(), dag.succs[i].end());
        dag.succs[i].erase(std::unique(dag.succs[i].begin(), dag.succs[i].end()), dag.succs[i].end());
    }
    dag.live_candidates.assign(dag.n + 1, {});
    for (int t = 1; t < dag.n; ++t) {
        for (int i = 0; i < t; ++i) {
            if (dag.last_use[i] >= t) dag.live_candidates[t].push_back(i);
        }
    }
    return dag;
}

int main(int argc, char** argv) {
    std::string input_path;
    double time_limit = 0.25;
    uint64_t seed = 42;
    bool emit_schedule = false;
    bool heuristic_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (arg == "--schedule") emit_schedule = true;
        else if (arg == "--dtr-only") heuristic_only = true;
        else input_path = arg;
    }

    int64_t budget = 0;
    DAG dag;
    if (!input_path.empty()) {
        std::ifstream fin(input_path);
        if (!fin) {
            std::cerr << "Cannot open " << input_path << "\n";
            return 1;
        }
        dag = read_dag(fin, budget);
    } else {
        dag = read_dag(std::cin, budget);
    }

    auto t_start = std::chrono::steady_clock::now();
    SolverContext ctx(dag, budget);

    State best;
    if (heuristic_only) {
        best = build_forward_dtr(ctx);
    } else {
        // Multi-start constructive portfolio (fast & diverse)
        std::vector<State> starts;
        starts.push_back(build_forward_dtr(ctx));
        starts.push_back(build_from_empty_dp(ctx));
        starts.push_back(build_full_dp(ctx));
        if (dag.n <= 180) {
            starts.push_back(build_greedy_evict(ctx, true));
            if (dag.n <= 80) {
                starts.push_back(build_greedy_evict(ctx, false));
            }
        }

        best = starts[0];
        for (size_t k = 1; k < starts.size(); ++k) {
            if (is_strictly_better(starts[k], best)) best = starts[k];
        }

        double spent = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        double rem = std::max(0.01, time_limit - spent);
        State opt = optimize_v2(ctx, best, rem, seed);
        if (is_strictly_better(opt, best)) best = opt;
    }

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    best.recompute_max_peak();

    std::cout << "{\n";
    std::cout << "  \"n\": " << dag.n << ",\n";
    std::cout << "  \"budget\": " << budget << ",\n";
    std::cout << "  \"base_compute\": " << dag.total_base_compute << ",\n";
    std::cout << "  \"feasible\": " << (best.total_violation == 0 ? "true" : "false") << ",\n";
    std::cout << "  \"total_compute\": " << best.total_compute << ",\n";
    std::cout << "  \"overhead_ratio\": " << std::fixed << std::setprecision(4)
              << ((double)best.total_compute / std::max<int64_t>(1, dag.total_base_compute)) << ",\n";
    std::cout << "  \"peak_mem\": " << best.max_peak << ",\n";
    std::cout << "  \"violation\": " << best.total_violation << ",\n";
    std::cout << "  \"time_s\": " << std::fixed << std::setprecision(6) << total_s;

    if (emit_schedule) {
        std::cout << ",\n  \"S\": [";
        for (int t = 0; t < dag.n; ++t) {
            if (t > 0) std::cout << ", ";
            std::cout << "[";
            bool first = true;
            for (int i : dag.live_candidates[t]) {
                if (best.S[t].test(i)) {
                    if (!first) std::cout << ",";
                    std::cout << i;
                    first = false;
                }
            }
            std::cout << "]";
        }
        std::cout << "],\n  \"R\": [";
        for (int t = 0; t < dag.n; ++t) {
            if (t > 0) std::cout << ", ";
            auto rv = ctx.get_R(t, best.S[t], best.S[t + 1]);
            std::cout << "[";
            for (size_t k = 0; k < rv.size(); ++k) {
                if (k > 0) std::cout << ",";
                std::cout << rv[k];
            }
            std::cout << "]";
        }
        std::cout << "]";
    }
    std::cout << "\n}\n";
    return 0;
}
