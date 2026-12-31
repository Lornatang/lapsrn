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
import hashlib
import io
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from lapsrn.config import Config
from lapsrn.models.networks import LapSRN
from lapsrn.utils import files
from lapsrn.utils.checkpoint import TrainingProgress, convert_legacy_checkpoint, initialize_model, load_model, save_weights


def test_interrupted_checkpoint_preserves_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_config: Config) -> None:
    """Fail during the background last.pt write, then recover the original experiment.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        monkeypatch (pytest.MonkeyPatch): Scope patches and restore the original behavior after the test.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    from lapsrn import train

    run = train(sample_config, device="cpu", output=tmp_path)
    path = run / "last.pt"
    before = path.read_bytes()
    cfg = replace(sample_config, train=replace(sample_config.train, epochs=2))
    original = torch.save

    def interrupt(state: dict, target: Path) -> None:
        """Simulate an interrupted checkpoint serialization.

        Args:
            state (dict): Payload submitted to the checkpoint writer.
            target (Path): Temporary file used for the atomic replacement.
        """
        if Path(target).name.startswith(".last.pt."):
            target.write_bytes(b"incomplete")
            raise OSError("interrupted")
        original(state, target)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            train(cfg, device="cpu", resume=path)
    assert not list(run.glob(".last.pt.*")) and path.read_bytes() == before
    assert torch.load(path, weights_only=True)["progress"]["epoch"] == 1
    (run / "metrics.csv").write_bytes(b"truncated")
    (run / "best.pt").unlink()
    train(cfg, device="cpu", resume=path)
    assert len((run / "metrics.csv").read_text().splitlines()) == 3
    assert (run / "best.pt").read_bytes() == (run / "best_psnr.pt").read_bytes()


def test_download_rejects_corruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep existing files and never publish an incomplete download.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        monkeypatch (pytest.MonkeyPatch): Scope patches and restore the original behavior after the test.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(files, "urlopen", lambda *args, **kwargs: io.BytesIO(b"bad download"))
    with pytest.raises(ValueError, match="SHA-256"):
        files.download_weights("lapsrn")
    assert not files.WEIGHTS.exists()
    files.WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    files.WEIGHTS.write_bytes(b"existing")
    with pytest.raises(ValueError, match="SHA-256"):
        files.download_weights("lapsrn")
    assert files.WEIGHTS.read_bytes() == b"existing"


@pytest.mark.parametrize("payload", [{"weight": torch.zeros(1)}, {"state_dict": {}}, {"kind": "unknown", "state_dict": {}}])
def test_rejects_incompatible_archives(tmp_path: Path, payload: dict) -> None:
    """Only explicitly versioned exports and training snapshots are accepted.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        payload (dict): Malformed payload to reject before loading a network.
    """
    path = tmp_path / "unrecognized.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="Expected"):
        load_model(path, torch.device("cpu"))


def test_rejects_mismatched_parameters(tmp_path: Path) -> None:
    """Reject strict parameter mismatches and invalid architectures.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
    """
    invalid = tmp_path / "invalid.pt"
    torch.save({"kind": "lapsrn.model.v1", "architecture": {"channels": 0, "num_layers": 2}, "parameters": {}}, invalid)
    with pytest.raises(ValueError, match="architecture"):
        load_model(invalid, torch.device("cpu"))
    mismatched = tmp_path / "mismatched.pt"
    torch.save({"kind": "lapsrn.model.v1", "architecture": {"channels": 8, "num_layers": 2}, "parameters": {}}, mismatched)
    with pytest.raises(ValueError, match="do not match"):
        load_model(mismatched, torch.device("cpu"))


def test_download_model_name_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Use the recipe name for the CLI while caching the checksum-pinned file.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        monkeypatch (pytest.MonkeyPatch): Scope patches and restore the original behavior after the test.
        capsys (pytest.CaptureFixture[str]): Captured CLI output and diagnostics.
    """
    from lapsrn.cli import main

    monkeypatch.chdir(tmp_path)
    payload = b"model"
    monkeypatch.setattr(files, "SHA256", hashlib.sha256(payload).hexdigest())

    def fetch(url: str, *, timeout: int) -> io.BytesIO:
        """Require the model asset from this project versioned release.

        Args:
            url (str): Requested weight URL.
            timeout (int): Maximum time allowed for the request, in seconds.

        Returns:
            io.BytesIO: Stream containing the synthetic download payload.
        """
        assert url == f"{files.RELEASE_URL}/lapsrn.pt"
        return io.BytesIO(payload)

    monkeypatch.setattr(files, "urlopen", fetch)
    main(["download", "lapsrn"])
    expected = Path("results", "pretrained_models", files.FILENAME)
    assert Path(capsys.readouterr().out.strip()) == expected
    assert expected.read_bytes() == payload
    monkeypatch.setattr(files, "urlopen", lambda *args, **kwargs: pytest.fail("unexpected download"))
    assert files.download_weights("lapsrn") == expected
    with pytest.raises(ValueError, match="Unknown model"):
        files.download_weights("unknown")


def test_initialization_export(tmp_path: Path, sample_config: Config) -> None:
    """Check standalone strict weights and matching architecture before training.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    path = tmp_path / "custom.pt"
    cfg = replace(sample_config.model, initial_weights=str(path))
    model = initialize_model(sample_config.model, None)
    save_weights(path, model)
    assert set(torch.load(path, weights_only=True)) == {"kind", "architecture", "parameters"}
    restored = initialize_model(cfg, None)
    assert restored.training
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="architecture"):
        initialize_model(replace(cfg, num_layers=3), None)


@pytest.mark.parametrize("depth", [5, 10])
def test_legacy_conversion_preserves_outputs(tmp_path: Path, depth: int) -> None:
    """Convert a legacy flat checkpoint and preserve exact predictions.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        depth (int): Number of convolution layers per pyramid level in the legacy checkpoint.
    """
    torch.manual_seed(17)
    model = LapSRN(num_layers=depth).eval()
    legacy = tmp_path / "legacy.pth.tar"
    torch.save({"epoch": 0, "best_psnr": 0.0, "state_dict": model.state_dict(), "optimizer": {}, "scheduler": {}}, legacy)
    converted = convert_legacy_checkpoint(legacy, tmp_path / "lapsrn.pt")
    assert set(torch.load(converted, weights_only=True)) == {"kind", "architecture", "parameters"}
    restored = load_model(converted, torch.device("cpu"))
    assert restored.architecture == {"channels": 64, "num_layers": depth}
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    x = torch.rand(1, 1, 4, 4)
    with torch.inference_mode():
        expected = model(x)
        actual = restored(x)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    raw = tmp_path / "raw.pth"
    torch.save(model.state_dict(), raw)
    assert convert_legacy_checkpoint(raw, tmp_path / "raw-lapsrn.pt").is_file()
    broken = tmp_path / "broken.pt"
    torch.save({"state_dict": {"conv1.0.weight": torch.zeros(1)}}, broken)
    with pytest.raises(ValueError, match="Legacy"):
        convert_legacy_checkpoint(broken, tmp_path / "broken-out.pt")


def test_best_selection() -> None:
    """Maximize PSNR and SSIM independently and keep earlier weights on ties."""
    state = TrainingProgress()
    assert state.finish_epoch(20, 0.9) == ["psnr", "ssim"]
    assert state.finish_epoch(20, 0.95) == ["ssim"]
    assert state.finish_epoch(21, 0.8) == ["psnr"]
    assert (state.best_psnr, state.best_ssim) == (21, 0.95)
