import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rcnn.synth import SceneConfig, make_scene  # noqa: E402


@pytest.fixture(scope="session")
def scenes():
    cfg = SceneConfig(size=192)
    return [make_scene(s, cfg) for s in range(6)]
