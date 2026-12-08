"""Enumerate the performance–compatibility frontier with python -m src.pareto."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .brute_force import position_valid_lineups
from .experiments import candidate_pool, compatibility_matrix
from .objective import lineup_value
from .optimization import QUOTAS, ROOT


def pareto_front(pool, minimum, maximum):
    groups = tuple(tuple(np.flatnonzero(pool["position_group"].eq(group))) for group in QUOTAS)
    salaries = pool["Salary_USD"].to_numpy()
    individual = pool["v"].to_numpy()
    compatibility = compatibility_matrix(pool).to_numpy()
    best_by_performance = {}
    feasible = 0
    for lineup in position_valid_lineups(groups, tuple(QUOTAS.values())):
        salary = sum(salaries[i] for i in lineup)
        if not minimum <= salary <= maximum:
            continue
        feasible += 1
        performance, synergy, _ = lineup_value(lineup, individual, compatibility, 0.5)
        # Collapse floating-point differences in mathematically equal scores.
        performance, synergy = round(performance, 12), round(synergy, 12)
        previous = best_by_performance.get(performance)
        if previous is None or synergy > previous[0]:
            best_by_performance[performance] = (synergy, salary, lineup)

    front = []
    best_synergy = -1
    for performance, (synergy, salary, lineup) in sorted(best_by_performance.items(), reverse=True):
        if synergy > best_synergy:
            front.append((performance, synergy, salary, lineup))
            best_synergy = synergy
    return front, feasible


def optimal_weights(performance, synergy, front):
    # Each other point imposes a lower or upper limit on λ from
    # (1 - λ) * performance + λ * synergy >= its weighted score.
    low, high = 0.0, 1.0
    for other_performance, other_synergy, _, _ in front:
        gap = performance - other_performance
        slope_gap = synergy - other_synergy - gap
        if slope_gap > 0:
            low = max(low, -gap / slope_gap)
        elif slope_gap < 0:
            high = min(high, -gap / slope_gap)
    return (low, high) if low <= high else (None, None)


def main():
    results = ROOT / "results"
    sweep = pd.read_csv(results / "optimization_sweep.csv")
    merged = pd.read_csv(ROOT / "data" / "merged_players.csv")
    eligible = merged.loc[merged["eligible"]]
    records = []
    for size, runs in sweep.groupby("candidate_count", sort=True):
        pool = candidate_pool(eligible, size)
        front, feasible = pareto_front(pool, 107_225_000, 123_721_000)
        assert runs["feasible_lineups"].eq(feasible).all()
        sampled_points = {}
        for run in runs.rename(columns={"lambda": "weight"}).itertuples():
            point = (round(run.individual_average, 12), round(run.compatibility_average, 12))
            sampled_points.setdefault(point, []).append(run.weight)
            weight = run.weight
            best = max((1 - weight) * v + weight * s for v, s, _, _ in front)
            assert abs(best - run.objective) < 1e-11

        for performance, synergy, salary, lineup in front:
            low, high = optimal_weights(performance, synergy, front)
            weights = sampled_points.get((performance, synergy), [])
            records.append({
                "candidate_count": size,
                "individual_average": performance,
                "compatibility_average": synergy,
                "salary_usd": salary,
                "lineup": " | ".join(pool.iloc[list(lineup)]["Player"]),
                "lambda_min": low,
                "lambda_max": high,
                "sampled_lambdas": " | ".join(map(str, weights)),
                "status": ("Found in sweep" if weights else
                           "Optimal at another weight" if low is not None else
                           "No optimal weight"),
            })
        print(f"N={size}: {feasible:,} feasible lineups, {len(front)} frontier points.", flush=True)

    points = pd.DataFrame(records)
    points.to_csv(results / "pareto_front.csv", index=False)
    colors = {
        "Found in sweep": "#1763a6",
        "Optimal at another weight": "#178364",
        "No optimal weight": "#ad4b13",
    }
    selected_sizes = [points["candidate_count"].min(), points["candidate_count"].max()]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    for axis, size in zip(axes, selected_sizes):
        selected = points.loc[points["candidate_count"].eq(size)]
        axis.plot(selected["individual_average"], selected["compatibility_average"],
                  color="#a2a8af", linewidth=1, zorder=1)
        for status, color in colors.items():
            group = selected.loc[selected["status"].eq(status)]
            axis.scatter(group["individual_average"], group["compatibility_average"],
                         color=color, label=status, s=35, zorder=2)
        axis.set(title=f"{size} candidates", xlabel="Average individual performance")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Average pairwise compatibility")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=3, frameon=False)
    figure.suptitle("NBA starting lineup Pareto fronts")
    figure.tight_layout(rect=(0, 0.08, 1, 0.95))
    figure.savefig(results / "pareto_front.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
