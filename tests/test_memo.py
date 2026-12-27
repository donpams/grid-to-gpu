"""The memo must not describe a winner the model no longer picks."""

import pytest

from grid_to_gpu.memo import write


def test_memo_refuses_to_describe_a_different_winner():
    with pytest.raises(SystemExit, match="Rewrite the memo"):
        write({"lead": "Omaha", "backup": "Memphis"}, None, None, 0, 0)
