from __future__ import annotations

import pandas as pd

from scale_atlas import __version__


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_expected_feature_frame() -> None:
    frame = pd.DataFrame({"high_tip": [0, 1], "trip_distance": [1.0, 2.0]})
    assert frame["high_tip"].mean() == 0.5
