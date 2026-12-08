from functools import cache
from math import comb

from .objective import lineup_value


def solve(groups, quotas, salaries, individual, compatibility, weight, minimum, maximum):
    """Search include/exclude decisions depth-first with admissible bounds."""
    group_of = {i: g for g, group in enumerate(groups) for i in group}
    count = len(salaries)
    best = None
    best_score = float("-inf")
    stats = dict(nodes_explored=0, position_pruned=0, salary_pruned=0, objective_pruned=0)

    # Highest possible value of any pair of future picks at each depth.
    suffix_pair_max = [0.0] * (count + 1)
    for i in range(count - 2, -1, -1):
        suffix_pair_max[i] = max(suffix_pair_max[i + 1], max(compatibility[i][i + 1:]))

    @cache
    def salary_bounds(start, needs):
        options = tuple(tuple(i for i in group if i >= start) for group in groups)
        if any(len(group) < need for group, need in zip(options, needs)):
            return None
        low = high = 0
        for group, need in zip(options, needs):
            if need:
                ordered = sorted(salaries[i] for i in group)
                low += sum(ordered[:need])
                high += sum(ordered[-need:])
        return options, low, high

    def visit(start, needs, picks, salary, partial):
        nonlocal best, best_score
        stats["nodes_explored"] += 1
        remaining = sum(needs)
        if not remaining:
            if minimum <= salary <= maximum:
                score = lineup_value(picks, individual, compatibility, weight)[2]
                if score > best_score or (score == best_score and picks < best):
                    best, best_score = picks, score
            else:
                stats["salary_pruned"] += 1
            return

        bounds = salary_bounds(start, needs)
        if bounds is None:
            stats["position_pruned"] += 1
            return
        options, low, high = bounds
        if salary + low > maximum or salary + high < minimum:
            stats["salary_pruned"] += 1
            return

        def marginal(i):
            return ((1 - weight) * individual[i] / 5
                    + weight * sum(compatibility[i][j] for j in picks) / 10)

        # Bound the new players' individual and cross terms by the best
        # remaining marginals in each group. Bound future-future pairs separately.
        upper = partial + sum(
            sum(sorted((marginal(i) for i in group), reverse=True)[:need])
            for group, need in zip(options, needs) if need
        )
        upper += weight * comb(remaining, 2) * suffix_pair_max[start] / 10
        if upper < best_score - 1e-12:
            stats["objective_pruned"] += 1
            return

        group = group_of[start]
        if needs[group]:
            next_needs = list(needs)
            next_needs[group] -= 1
            visit(start + 1, tuple(next_needs), (*picks, start),
                  salary + salaries[start], partial + marginal(start))
        visit(start + 1, needs, picks, salary, partial)

    visit(0, quotas, (), 0, 0.0)
    return best, stats
