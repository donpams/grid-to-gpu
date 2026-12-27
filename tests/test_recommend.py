"""Tests for the tipping-point logic (no processed data files needed)."""

import pandas as pd
import pytest

from grid_to_gpu.recommend import backup_values, latest_wait, write


def test_latest_wait_finds_the_last_month_that_works():
    assert latest_wait(50, lambda m: 100 - m, lo=31) == 50
    assert latest_wait(50, lambda m: 60 - m, lo=31) is None       # already too late at the earliest date


def test_a_backup_is_worth_only_what_switching_gains():
    actual = pd.DataFrame({"lead": [10.0, 10.0], "a": [14.0, 2.0], "b": [9.0, 9.0]})
    seen = actual                                                 # perfect information
    v = backup_values(actual, seen, "lead")
    assert v["a"] == pytest.approx(2.0)                           # +4 half the time, never take the 2
    assert v["b"] == 0                                            # never better, so worth nothing
    assert v.index[0] == "a"


def test_bad_information_can_make_a_backup_costly():
    actual = pd.DataFrame({"lead": [10.0], "a": [4.0]})
    seen = pd.DataFrame({"lead": [10.0], "a": [11.0]})
    assert backup_values(actual, seen, "lead")["a"] == -6


def test_document_refuses_to_describe_a_different_winner():
    with pytest.raises(SystemExit, match="Rewrite the argument"):
        write({"lead": "Omaha", "backup": "Memphis"})
