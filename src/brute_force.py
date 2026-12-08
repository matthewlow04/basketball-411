from itertools import combinations, product

from .objective import lineup_value


def position_valid_lineups(groups, quotas):
    for picks in product(*(combinations(group, quota) for group, quota in zip(groups, quotas))):
        yield tuple(sorted(i for pick in picks for i in pick))


def solve(groups, quotas, salaries, individual, compatibility, weight, minimum, maximum):
    """Enumerate all position-valid lineups and score the salary-feasible ones."""
    best = None
    best_score = float("-inf")
    explored = feasible = 0
    for lineup in position_valid_lineups(groups, quotas):
        explored += 1
        if not minimum <= sum(salaries[i] for i in lineup) <= maximum:
            continue
        feasible += 1
        score = lineup_value(lineup, individual, compatibility, weight)[2]
        if score > best_score or (score == best_score and lineup < best):
            best, best_score = lineup, score
    return best, {"lineups_checked": explored, "feasible_lineups": feasible}
