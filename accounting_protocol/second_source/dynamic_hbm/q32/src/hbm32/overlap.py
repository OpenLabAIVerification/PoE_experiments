"""Best possible separation on a fixed sample using one upper deadline per recipe."""

from bisect import bisect_left, bisect_right


def curve(cells):
    """For every feasible local rejection budget, maximize rejections of mixed replies.

    Durations are positive integer nanoseconds. The local observation count, including
    ties, sets the horizontal scale. Output index b is an upper budget, not an exact
    required number of rejected local replies.
    """
    if not cells:
        raise ValueError("no measurements")
    best = [0]
    for local, host in cells:
        local = sorted(local)
        host = sorted(host)
        if not local or not host or min(local[0], host[0]) <= 0:
            raise ValueError("missing or nonpositive times")
        # A limit in a gap between local times can move down to the
        # nearest lower local value without rejecting another local reply.
        options = [
            (len(local) - bisect_right(local, t), len(host) - bisect_right(host, t))
            for t in (0, *sorted(set(local)))
        ]
        new = [0] * (len(best) + len(local))
        for cost, gain in options:
            for spent, rejected in enumerate(best):
                i = cost + spent
                new[i] = max(new[i], rejected + gain)
        for i in range(1, len(new)):
            new[i] = max(new[i], new[i - 1])
        best = new
    return best


def describe(cells):
    data = list(cells)
    local = sum(len(a) for a, _ in data)
    host = sum(len(b) for _, b in data)
    best = curve(data)
    if len(best) != local + 1 or best[-1] != host:
        raise ValueError("incomplete deadline curve")
    return dict(
        local=local,
        host=host,
        max_host_by_local_budget=best,
        at_most_local_percent={
            str(p): dict(local_budget=local * p // 100, max_host=best[local * p // 100])
            for p in (0, 1, 5, 10)
        },
        at_least_host_percent={
            str(p): dict(
                host_goal=(host * p + 99) // 100,
                min_local=bisect_left(best, (host * p + 99) // 100),
            )
            for p in (50, 90)
        },
    )
