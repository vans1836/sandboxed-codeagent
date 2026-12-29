import pytest

from intervals import merge_intervals, total_covered


def test_empty():
    assert merge_intervals([]) == []


def test_disjoint():
    assert merge_intervals([(1, 2), (4, 5)]) == [(1, 2), (4, 5)]


def test_overlapping():
    assert merge_intervals([(1, 4), (2, 6)]) == [(1, 6)]


def test_unsorted_input():
    assert merge_intervals([(8, 10), (1, 3), (2, 4)]) == [(1, 4), (8, 10)]


def test_touching_intervals_merge():
    assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]


def test_contained_intervals():
    assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]


def test_returns_tuples():
    assert all(isinstance(i, tuple) for i in merge_intervals([(1, 2), (3, 4)]))


def test_input_is_not_modified():
    data = [[5, 6], [1, 2], [2, 3]]
    merge_intervals(data)
    assert data == [[5, 6], [1, 2], [2, 3]]


def test_accepts_a_generator():
    assert merge_intervals((i, i + 1) for i in range(0, 6, 2)) == [(0, 1), (2, 3), (4, 5)]


def test_invalid_interval():
    with pytest.raises(ValueError):
        merge_intervals([(1, 2), (3, 1)])


def test_total_covered_counts_overlap_once():
    assert total_covered([(1, 4), (2, 6)]) == 5


def test_total_covered_empty():
    assert total_covered([]) == 0
