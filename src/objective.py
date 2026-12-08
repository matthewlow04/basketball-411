from itertools import combinations


def lineup_value(indices, individual, compatibility, weight):
    """Return average individual value, average compatibility, and objective."""
    performance = sum(individual[i] for i in indices) / 5
    synergy = sum(compatibility[i][j] for i, j in combinations(indices, 2)) / 10
    return performance, synergy, (1 - weight) * performance + weight * synergy
