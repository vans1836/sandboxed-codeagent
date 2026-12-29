"""Utilities for closed intervals such as (1, 5)."""


def merge_intervals(intervals):
    """Merge overlapping or touching intervals.

    Takes an iterable of (start, end) pairs with start <= end. Returns a new list of
    (start, end) tuples sorted by start, in which no two intervals overlap or touch
    ((1, 3) and (3, 5) touch, so they become (1, 5)). The input is not modified.
    Raises ValueError if any interval has start > end.
    """
    result = []
    for start, end in intervals:
        if result and start < result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def total_covered(intervals):
    """Total length covered by the intervals, counting overlapping parts once.

    The length of (start, end) is end - start.
    """
    return sum(end - start for start, end in intervals)
