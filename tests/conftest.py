import os

import pytest


@pytest.fixture(scope="session")
def small_model(tmp_path_factory):
    from verifystack.models import make_mobilenet_v2
    path = str(tmp_path_factory.mktemp("models") / "m.onnx")
    make_mobilenet_v2(path, resolution=96, num_classes=100)
    return path
