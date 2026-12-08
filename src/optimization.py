"""Run with python -m src.optimization from the project root."""
import argparse
import json
from math import isclose
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import branch_and_bound, brute_force
from .objective import lineup_value

ROOT = Path(__file__).resolve().parents[1]
PLAYER_ID = "Player-additional"
QUOTAS = {"Guard": 2, "Forward": 2, "Center": 1}


def compare(candidate_count=40, weight=0.5, minimum=107_225_000, maximum=123_721_000):
    players = pd.read_csv(ROOT / "data" / f"top{candidate_count}_players.csv").set_index(PLAYER_ID)
    matrix = pd.read_csv(
        ROOT / "results" / f"compatibility_matrix_{candidate_count}.csv", index_col=PLAYER_ID
    )
    if len(players) != candidate_count:
        raise ValueError(f"Expected {candidate_count} candidates, found {len(players)}.")
    return compare_pool(players, matrix, weight, minimum, maximum)


def compare_pool(players, matrix, weight=0.5, minimum=107_225_000, maximum=123_721_000):
    if not 0 <= weight <= 1 or not 0 <= minimum <= maximum:
        raise ValueError("Use a weight in [0, 1] and ordered, nonnegative salary limits.")
    ids = players.index
    if (ids.hasnans or not ids.is_unique
            or not matrix.index.is_unique or not matrix.columns.is_unique
            or set(matrix.index) != set(ids) or set(matrix.columns) != set(ids)):
        raise ValueError("Candidate and compatibility files must have identical unique player IDs.")
    groups = tuple(tuple(np.flatnonzero(players["position_group"].eq(group))) for group in QUOTAS)
    if sum(map(len, groups)) != len(players):
        raise ValueError("Every candidate must be classified as Guard, Forward, or Center.")
    salaries = players["Salary_USD"].to_numpy(dtype=float)
    individual = players["v"].to_numpy(dtype=float)
    compatibility = matrix.loc[ids, ids].to_numpy(dtype=float)
    if (not np.isfinite(salaries).all() or not (salaries >= 0).all()
            or not ((individual >= 0) & (individual <= 1)).all()
            or not ((compatibility >= 0) & (compatibility <= 1)).all()
            or not np.array_equal(compatibility, compatibility.T)
            or np.any(np.diag(compatibility))):
        raise ValueError("Expected valid salaries, normalized scores, and a symmetric zero-diagonal matrix.")

    report = {
        "candidate_count": len(players),
        "lambda": weight,
        "minimum_salary_usd": minimum,
        "maximum_salary_usd": maximum,
        "lineup_quotas": QUOTAS,
    }
    for name, solver in (("brute_force", brute_force), ("branch_and_bound", branch_and_bound)):
        start = perf_counter()
        lineup, stats = solver.solve(groups, tuple(QUOTAS.values()), salaries, individual,
                                     compatibility, weight, minimum, maximum)
        result = {"runtime_seconds": perf_counter() - start, **stats, "lineup": None}
        if lineup is not None:
            selected = players.iloc[list(lineup)]
            total_salary = float(selected["Salary_USD"].sum())
            assert len(set(lineup)) == 5
            assert selected["position_group"].value_counts().to_dict() == QUOTAS
            assert minimum <= total_salary <= maximum
            performance, synergy, score = lineup_value(lineup, individual, compatibility, weight)
            result.update(
                lineup=selected.reset_index()[[PLAYER_ID, "Player", "Pos", "Salary_USD"]].to_dict("records"),
                salary_usd=total_salary, individual_average=float(performance),
                compatibility_average=float(synergy), objective=float(score),
            )
        report[name] = result

    baseline = report["brute_force"].get("objective")
    bounded = report["branch_and_bound"].get("objective")
    if baseline is None or bounded is None:
        if baseline != bounded:
            raise RuntimeError("Solvers disagree about lineup feasibility.")
    elif not isclose(baseline, bounded, rel_tol=0, abs_tol=1e-12):
        raise RuntimeError("Branch and Bound did not match the brute-force optimum.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=int, default=40)
    parser.add_argument("--lambda", type=float, dest="weight", default=0.5)
    parser.add_argument("--min-salary", type=int, default=107_225_000)
    parser.add_argument("--max-salary", type=int, default=123_721_000)
    parser.add_argument("--output", type=Path, help="Optional path to save the JSON report.")
    args = parser.parse_args()
    report = compare(args.candidates, args.weight, args.min_salary, args.max_salary)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
