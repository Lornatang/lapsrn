# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import os
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import pytest
import torch

from lapsrn import Predictor, load_config
from lapsrn.utils.checkpoint import initialize_model, load_model
from lapsrn.utils.files import RELEASE_URL, download_weights

pytestmark = pytest.mark.skipif(os.getenv("LAPSRN_RELEASE_TESTS") != "1", reason="Set LAPSRN_RELEASE_TESTS=1 to fetch pretrained weights")


def test_release_manifest_matches_package() -> None:
    """Check that manual downloads and the installed CLI use identical checksums."""
    with urlopen(f"{RELEASE_URL}/SHA256SUMS", timeout=30) as response:
        assert response.read() == files("lapsrn").joinpath("SHA256SUMS").read_bytes()


def test_release_weights_match_reference() -> None:
    """Check state-dict count and numerical pyramid outputs from the released checkpoint."""
    path = download_weights("lapsrn")
    assert torch.load(path, map_location="cpu", weights_only=True)["kind"] == "lapsrn.model.v1"
    model = load_model(path, torch.device("cpu"))
    assert len(model.state_dict()) == 50
    torch.manual_seed(123)
    x = torch.rand(1, 1, 12, 16)
    expected = {
        0: (387.20892333984375, 0.5041782855987549),
        1: (1541.8641357421875, 0.5019088983535767),
        2: (5991.88671875, 0.4876209795475006),
    }
    with torch.inference_mode():
        outputs = model(x)
    for index, (total, mean) in expected.items():
        output = outputs[index]
        assert output.shape == (1, 1, 12 * 2 ** (index + 1), 16 * 2 ** (index + 1))
        assert output.sum().item() == pytest.approx(total, abs=1e-3)
        assert output.mean().item() == pytest.approx(mean, abs=1e-6)


def test_release_weights_initialize_training() -> None:
    """Use the released weights as a valid starting point for new training runs."""
    path = download_weights("lapsrn")
    config = load_config()
    model = initialize_model(replace(config.model, initial_weights=str(path)), None)
    reference = load_model(path, torch.device("cpu"))
    assert model.training and all(parameter.requires_grad for parameter in model.parameters())
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)


def test_bundled_example() -> None:
    """Reproduce the bundled sample output with the released weights."""
    predictor = Predictor(download_weights("lapsrn"), device="cpu", scale=4)
    actual = predictor(Path("assets", "bird_lr.png"))
    expected = cv2.imread(str(Path("assets", "bird_sr.png")))
    assert actual.shape == expected.shape == (288, 288, 3)
    assert np.abs(actual.astype(int) - expected.astype(int)).max() <= 1


def test_default_recipe_uses_packaged_benchmarks() -> None:
    """Keep the packaged recipe independent of download caches."""
    config = load_config()
    assert config.name == "lapsrn"
    assert config.evaluation.scale == 4
    assert [benchmark.name for benchmark in config.evaluation.benchmarks] == ["Set5", "Set14", "BSD100", "Urban100"]
