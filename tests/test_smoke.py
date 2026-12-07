#!/usr/bin/env python3
"""Standalone CI test suite for remat-zero (zero external dependencies)."""

import json
import subprocess
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "remat_zero"


def run_case(dag_text: str, extra_args: list[str] | None = None) -> dict:
    cmd = [str(BIN), "--time", "0.1", "--seed", "42", "--schedule"] + (extra_args or [])
    p = subprocess.run(cmd, input=dag_text, text=True, capture_output=True, check=True)
    return json.loads(p.stdout)


def make_chain(n: int, budget: int) -> str:
    # Forward 0..k-1, backward k..2k-1 with skip edges i -> (2k-1-i)
    lines = [f"{n} {n - 1 + n // 2} {budget}"]
    for _ in range(n):
        lines.append("10 10")
    for i in range(n - 1):
        lines.append(f"{i} {i + 1}")
    half = n // 2
    for i in range(half):
        j = n - 1 - i
        if j > i + 1:
            lines.append(f"{i} {j}")
    # Fix exact edge count in header
    edges = lines[1 + n :]
    lines[0] = f"{n} {len(edges)} {budget}"
    return "\n".join(lines) + "\n"


def main():
    # 1. Generous budget -> zero recomputation (overhead_ratio == 1.0)
    d = run_case(make_chain(10, 200))
    assert d["feasible"] is True and d["total_compute"] == d["base_compute"], f"generous failed: {d}"
    assert d["peak_mem"] <= 200 and len(d["S"]) == 10 and len(d["R"]) == 10

    # 2. Tight budget -> feasible with recomputation, strictly <= budget
    d_tight = run_case(make_chain(16, 45))
    assert d_tight["feasible"] is True and d_tight["peak_mem"] <= 45, f"tight failed: {d_tight}"
    assert d_tight["total_compute"] >= d_tight["base_compute"]

    # 3. Beats or ties --dtr-only on tight budget
    d_dtr = run_case(make_chain(16, 45), ["--dtr-only"])
    if d_dtr["feasible"]:
        assert d_tight["total_compute"] <= d_dtr["total_compute"], f"lost to dtr: {d_tight} vs {d_dtr}"

    # 4. Impossible budget -> cleanly reports feasible == False
    d_imp = run_case(make_chain(8, 5))
    assert d_imp["feasible"] is False and d_imp["violation"] > 0, f"impossible should be infeasible: {d_imp}"

    # 5. Residual skip-connection DAG (ResNet-like)
    resnet = "\n".join([
        "12 15 55",
        "10 12", "15 12", "10 12", "15 12", "10 12", "20 12",
        "20 12", "10 12", "15 12", "10 12", "15 12", "10 12",
        "0 1", "1 2", "2 3", "3 4", "4 5", "5 6", "6 7", "7 8", "8 9", "9 10", "10 11",
        "0 2", "2 4", "4 7", "2 9",
    ]) + "\n"
    d_res = run_case(resnet)
    assert d_res["feasible"] is True and d_res["peak_mem"] <= 55, f"resnet failed: {d_res}"

    print("ALL 5 REMAT-ZERO SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
