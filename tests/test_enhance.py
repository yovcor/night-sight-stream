import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from enhance import Pipeline  # noqa: E402


def load():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def frame():
    return np.random.default_rng(0).integers(0, 80, (64, 64, 3), dtype=np.uint8)


def test_all_steps_off_returns_same_frame():
    cfg = load()
    for step in cfg["order"]:
        cfg[step]["enabled"] = False
    f = frame()
    assert np.array_equal(Pipeline(cfg).process(f), f)


def test_output_shape_and_type():
    cfg = load()
    for step in cfg["order"]:
        cfg[step]["enabled"] = True
    out = Pipeline(cfg).process(frame())
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8


def test_bad_config_is_rejected():
    cfg = load()
    cfg["gamma"]["value"] = -1
    with pytest.raises(ValueError):
        Pipeline(cfg)
