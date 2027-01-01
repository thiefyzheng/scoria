import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
from nano_profile import rank


def test_profile_merges_routes(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text("READY\nnano_route 10 5\nnano_route 20 4\n")
    b.write_text("nano_route 20 3\nnano_route 12 1\n")
    assert rank([a, b], 2) == [20, 10]
    with pytest.raises(ValueError):
        rank([a], 0)
    with pytest.raises(ValueError):
        rank([], 10)
