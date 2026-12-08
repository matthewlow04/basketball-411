"""Run the candidate-size and lambda sweep with python -m src.experiments."""
import argparse
import csv

import numpy as np
import pandas as pd

from .optimization import PLAYER_ID, ROOT, compare_pool

POOL_SHARES = {"Guard": 2, "Forward": 2, "Center": 1}


def candidate_pool(eligible, size):
    # For pool sizes divisible by five, two fifths are guards, two fifths
    # are forwards, and one fifth are centers.
    quotas = {group: size * share // 5 for group, share in POOL_SHARES.items()}
    ordered = eligible.sort_values(["BPM", PLAYER_ID], ascending=[False, True])
    rank = ordered.groupby("position_group").cumcount() + 1
    pool = ordered.loc[rank.le(ordered["position_group"].map(quotas))]
    if pool["position_group"].value_counts().to_dict() != quotas:
        raise ValueError(f"Insufficient eligible players for this pool: {quotas}")
    return pool.set_index(PLAYER_ID)


def compatibility_matrix(players):
    # Calculate the same four interactions as the compatibility notebook.
    interactions = []
    for left, right in (("T", "F"), ("P", "T"), ("P", "F"), ("D", "R")):
        products = np.outer(players[left], players[right])
        interactions.append(np.maximum(products, products.T))
    scores = np.sort(interactions, axis=0)[-2:].mean(axis=0)
    np.fill_diagonal(scores, 0)
    return pd.DataFrame(scores, index=players.index, columns=players.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[40, 50, 60, 80, 100])
    parser.add_argument("--weights", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1])
    args = parser.parse_args()
    if any(size < 5 or size % 5 for size in args.sizes):
        parser.error("Pool sizes must be positive multiples of five.")
    if any(not 0 <= weight <= 1 for weight in args.weights):
        parser.error("Weights must be in [0, 1].")

    merged = pd.read_csv(ROOT / "data" / "merged_players.csv")
    eligible = merged.loc[merged["eligible"]]
    output = ROOT / "results" / "optimization_sweep.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = None
        for size in args.sizes:
            pool = candidate_pool(eligible, size)
            matrix = compatibility_matrix(pool)
            for weight in args.weights:
                report = compare_pool(pool, matrix, weight)
                brute = report["brute_force"]
                bounded = report["branch_and_bound"]
                row = {
                    "candidate_count": size,
                    "lambda": weight,
                    "objective": brute.get("objective"),
                    "salary_usd": brute.get("salary_usd"),
                    "individual_average": brute.get("individual_average"),
                    "compatibility_average": brute.get("compatibility_average"),
                    "lineup": " | ".join(player["Player"] for player in brute["lineup"] or []),
                    "brute_force_seconds": brute["runtime_seconds"],
                    "bb_seconds": bounded["runtime_seconds"],
                    "lineups_checked": brute["lineups_checked"],
                    "feasible_lineups": brute["feasible_lineups"],
                    "bb_nodes_explored": bounded["nodes_explored"],
                    "bb_salary_pruned": bounded["salary_pruned"],
                    "bb_position_pruned": bounded["position_pruned"],
                    "bb_objective_pruned": bounded["objective_pruned"],
                }
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                print(f"N={size:3}, lambda={weight:.2f}, objective={row['objective']}, "
                      f"brute={row['brute_force_seconds']:.3f}s, B&B={row['bb_seconds']:.3f}s",
                      flush=True)


if __name__ == "__main__":
    main()
