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
import csv
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.distributed as dist
import yaml
from conftest import encode_image, make_image_pair, write_shard

from lapsrn import Predictor, evaluate, train
from lapsrn.cli import main
from lapsrn.config import BenchmarkSource, Config
from lapsrn.data.dataset import BenchmarkDataset, build_training_data, prepare_batch
from lapsrn.engine.runtime import TrainingContext
from lapsrn.engine.trainer import Trainer
from lapsrn.metrics.quality import compute_psnr_ssim
from lapsrn.models.networks import CharbonnierLoss
from lapsrn.utils.checkpoint import initialize_model, load_model, save_weights
from lapsrn.utils.image import merge_luma, replace_luma, rgb_to_y, tensor_to_bgr

CPU = torch.device("cpu")


@pytest.mark.parametrize("workers", [0, 1])
def test_resume_reproduces_continuous_training(sample_config: Config, tmp_path: Path, workers: int) -> None:
    """Compare all tensors, RNG streams, optimizer state, counters, history and exported weights.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
        workers (int): Number of persistent data loader workers.
    """
    cfg = replace(sample_config, data=replace(sample_config.data, workers=workers))
    target = replace(cfg, train=replace(cfg.train, epochs=2))
    full = train(target, device="cpu", output=tmp_path)
    run = train(cfg, device="cpu", output=tmp_path)
    resumed = train(target, device="cpu", resume=run / "last.pt")
    assert run == resumed != full
    actual = torch.load(run / "last.pt", weights_only=True)
    expected = torch.load(full / "last.pt", weights_only=True)
    _assert_identical(actual, expected)
    assert actual["progress"]["updates"] == 2 and len(actual["rows"]) == 2
    assert len((run / "metrics.csv").read_text().splitlines()) == 3
    assert [json.loads(s)["resume_epoch"] for s in (run / "history.jsonl").read_text().splitlines()] == [0, 1]
    assert json.loads((run / "environment.json").read_text())["precision"] == "fp32"
    assert list((run / "tensorboard" / "train").glob("events.out.tfevents.*"))
    scores = evaluate(target, weights=run / "model.pt", device="cpu")
    for key, value in scores["mean"].items():
        assert value == pytest.approx(actual["rows"][-1][key], abs=1e-6)
    assert scores["mean"]["psnr"] == pytest.approx((scores["datasets"]["A"]["psnr"] + scores["datasets"]["B"]["psnr"]) / 2)
    assert set(actual["states"]) == {"optimizer", "model", "ema", "scheduler", "scaler"}


def test_bad_resume_preserves_output(sample_config: Config, tmp_path: Path) -> None:
    """Reject invalid targets, conflicting options, changed data or broken state before writing anything.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    cfg = sample_config
    run = train(cfg, device="cpu", output=tmp_path)
    path = run / "last.pt"
    target = replace(cfg, train=replace(cfg.train, epochs=2))
    (run / "best.pt").unlink()
    (run / "metrics.csv").write_bytes(b"unchanged")

    def contents() -> dict[Path, bytes]:
        """Capture every existing artifact.

        Returns:
            dict[Path, bytes]: Existing run files and their bytes.
        """
        return {f: f.read_bytes() for f in run.rglob("*") if f.is_file()}

    before = contents()
    with pytest.raises(ValueError, match="higher"):
        train(cfg, device="cpu", resume=path)
    with pytest.raises(ValueError, match="either"):
        train(target, device="cpu", resume=path, initial_weights=run / "model.pt")
    with pytest.raises(ValueError, match="configuration"):
        train(replace(target, optimizer=replace(cfg.optimizer, lr=0.003)), device="cpu", resume=path)
    assert contents() == before
    for defect in ("moments", "progress", "scheduler", "ema", "best", "tensor"):
        data = torch.load(path, weights_only=True)
        if defect == "moments":
            data["states"]["optimizer"]["state"][0]["momentum_buffer"] = torch.zeros(1)
        elif defect == "progress":
            data["progress"]["step"] = 0
        elif defect == "scheduler":
            data["states"]["scheduler"]["last_epoch"] = 0
        elif defect == "ema":
            data["states"]["ema"]["n_averaged"].zero_()
        elif defect == "tensor":
            data["best"]["psnr"]["parameters"].pop("conv1.0.weight")
        else:
            data["best"].clear()
        broken = run / f"{defect}.pt"
        torch.save(data, broken)
        with pytest.raises(ValueError):
            train(target, device="cpu", resume=broken)
        broken.unlink()
        assert contents() == before
    write_shard(cfg.evaluation.benchmarks[0].dataset, [make_image_pair(value=80)])
    with pytest.raises(ValueError, match="configuration"):
        train(target, device="cpu", resume=path)
    assert contents() == before


@pytest.mark.parametrize("ema", [None, 0.5])
def test_initial_weights_start_new_run(sample_config: Config, tmp_path: Path, ema: float | None) -> None:
    """Start with fresh counters and export the exact validation network.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
        ema (float | None): EMA decay or None to export the current network.
    """
    cfg = replace(sample_config, train=replace(sample_config.train, ema_decay=ema))
    first = train(cfg, device="cpu", output=tmp_path)
    fresh = train(cfg, device="cpu", output=tmp_path, initial_weights=first / "model.pt")
    assert first != fresh
    last = torch.load(fresh / "last.pt", weights_only=True)
    assert last["progress"]["updates"] == 1
    exported = load_model(fresh / "model.pt", CPU)
    state = last["states"]["model"] if ema is None else {k[7:]: v for k, v in last["states"]["ema"].items() if k.startswith("module.")}
    torch.testing.assert_close(exported.state_dict(), state, rtol=0, atol=0)
    with pytest.raises(ValueError, match="standalone"):
        train(cfg, device="cpu", output=tmp_path, initial_weights=first / "last.pt")


def test_training_overfits_fixed_patch(sample_config: Config) -> None:
    """Check deep-supervision Charbonnier loss, gradient updates and milestone decay against one synthetic pair.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = replace(sample_config, optimizer=replace(sample_config.optimizer, name="adam", lr=1e-2, weight_decay=0.0, milestones=(1,)))
    torch.manual_seed(31)
    trainer = Trainer(cfg, TrainingContext(CPU))
    loader, _, _ = build_training_data(cfg, CPU)
    prepared = prepare_batch(next(iter(loader)), CPU)
    criterion = CharbonnierLoss(cfg.loss.epsilon)
    with torch.no_grad():
        srx2, srx4, srx8 = trainer.model(prepared["lrx8"])
        expected = cfg.loss.pixel * (criterion(srx2, prepared["lrx4"]) + criterion(srx4, prepared["lrx2"]) + criterion(srx8, prepared["hr"]))
    losses = [trainer.train_batch(prepared["lrx8"], prepared["lrx4"], prepared["lrx2"], hr=prepared["hr"]) for _ in range(13)]
    torch.testing.assert_close(losses[0], expected)
    assert losses[-1] < losses[0] and trainer.progress.updates == 13
    assert trainer.optimizer.param_groups[0]["lr"] == cfg.optimizer.lr
    trainer.scheduler.step()
    assert trainer.optimizer.param_groups[0]["lr"] == cfg.optimizer.lr * cfg.optimizer.gamma


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_optimizer_choices(sample_config: Config, name: str) -> None:
    """Build the configured optimizer and count one accepted update.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        name (str): Optimizer name from the recipe.
    """
    cfg = replace(sample_config, optimizer=replace(sample_config.optimizer, name=name, lr=1e-2, weight_decay=0.0))
    trainer = Trainer(cfg, TrainingContext(CPU))
    loader, _, _ = build_training_data(cfg, CPU)
    prepared = prepare_batch(next(iter(loader)), CPU)
    trainer.train_batch(prepared["lrx8"], prepared["lrx4"], prepared["lrx2"], hr=prepared["hr"])
    assert trainer.progress.updates == 1 and trainer.optimizer_steps == 1
    state = next(iter(trainer.optimizer.state.values()))
    assert ("exp_avg" in state and "exp_avg_sq" in state) if name == "adam" else "momentum_buffer" in state


def test_adam_resume_round_trip(sample_config: Config, tmp_path: Path) -> None:
    """Reproduce continuous training when resuming from Adam momentum state.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    cfg = replace(sample_config, optimizer=replace(sample_config.optimizer, name="adam", lr=1e-2, weight_decay=0.0))
    target = replace(cfg, train=replace(cfg.train, epochs=2))
    full = train(target, device="cpu", output=tmp_path)
    run = train(cfg, device="cpu", output=tmp_path)
    train(target, device="cpu", resume=run / "last.pt")
    _assert_identical(torch.load(run / "last.pt", weights_only=True), torch.load(full / "last.pt", weights_only=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_amp_training(sample_config: Config, tmp_path: Path) -> None:
    """Validate fused Adam, scaler and EMA under overflow, then score a CUDA export.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    device = torch.device("cuda")
    cfg = replace(sample_config, optimizer=replace(sample_config.optimizer, name="adam"))
    trainer = Trainer(cfg, TrainingContext(device))
    loader, _, _ = build_training_data(cfg, device)
    prepared = prepare_batch(next(iter(loader)), device)
    for factor in (float("inf"), 1.0, float("inf")):
        with next(trainer.model.parameters()).register_hook(lambda grad, factor=factor: grad * factor):
            trainer.train_batch(prepared["lrx8"], prepared["lrx4"], prepared["lrx2"], hr=prepared["hr"])
    assert trainer.progress.step == 3
    assert trainer.progress.updates == trainer.ema.n_averaged.item() == 1
    run = train(cfg, device="cuda", output=tmp_path)
    state = torch.load(run / "last.pt", weights_only=True)
    assert state["states"]["scaler"]["scale"] > 0 and state["rank_rng"][0]["cuda"] is not None
    assert evaluate(cfg, weights=run / "model.pt", device="cuda")["mean"]["psnr"] == pytest.approx(state["rows"][-1]["psnr"], abs=1e-4)


def _distributed_worker(rank: int, cfg: Config, root: Path, device: str) -> None:
    """Run the same resume boundary on both Gloo processes with a local rendezvous.

    Args:
        rank (int): Global process index.
        cfg (Config): One-epoch recipe shared by both workers.
        root (Path): Shared rendezvous and run directory.
        device (str): Device type used by both distributed processes.
    """
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2)
    try:
        run = train(cfg, device=device, output=root)
        train(replace(cfg, train=replace(cfg.train, epochs=2)), device=device, resume=run / "last.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two GPUs"))])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_distributed_training_restores_both_ranks(sample_config: Config, tmp_path: Path, device: str) -> None:
    """Exercise distributed training and the empty validation partition on rank one.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
        device (str): Device type used by both distributed processes.
    """
    torch.multiprocessing.spawn(_distributed_worker, args=(sample_config, tmp_path, device), nprocs=2)
    (run,) = (tmp_path / sample_config.name).iterdir()
    state = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    assert len(state["rank_rng"]) == state["settings"]["world_size"] == 2
    assert state["progress"]["updates"] == 2
    with (run / "metrics.csv").open() as f:
        assert [(int(r["A/num_images"]), int(r["B/num_images"])) for r in csv.DictReader(f)] == [(1, 2), (1, 2)]
    tolerance = 1e-5 if device == "cuda" else 1e-7
    assert evaluate(sample_config, run / "model.pt", device)["mean"]["psnr"] == pytest.approx(state["progress"]["psnr"], abs=tolerance)


def _assert_identical(actual: object, expected: object) -> None:
    """Compare every nested value, including RNG metadata, strings and tensor storage.

    Args:
        actual (object): Restored state after resuming from the first epoch.
        expected (object): Reference state after uninterrupted training.
    """
    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_identical(actual[key], value)
    elif isinstance(expected, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            _assert_identical(a, b)
    else:
        assert actual == expected


def test_cli_import_and_help_do_not_load_torch() -> None:
    """Basic help and downloads should work without the training stack."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, lapsrn.cli; assert 'torch' not in sys.modules and 'datasets' not in sys.modules and 'tensorboard' not in sys.modules",
        ],
        check=True,
    )
    help_result = subprocess.run([sys.executable, "-m", "lapsrn", "--help"], check=True, capture_output=True, text=True)
    for command in ("download", "train", "evaluate", "predict"):
        assert command in help_result.stdout


def test_cli_runs_training_evaluation_and_prediction(tmp_path: Path, sample_config: Config, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercise YAML configuration, selected benchmarks and folder prediction.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        capsys (pytest.CaptureFixture[str]): Captured CLI output and diagnostics.
    """
    recipe = tmp_path / "config.yaml"
    recipe.write_text(yaml.safe_dump(asdict(sample_config)))
    main(["train", "--config", str(recipe), "--device", "cpu", "--output", str(tmp_path)])
    run = Path(capsys.readouterr().out.strip().splitlines()[-1])
    dest = tmp_path / "eval"
    arguments = ["--weights", str(run / "model.pt"), "--device", "cpu", "--scale", "2"]
    main(["evaluate", "--config", str(recipe), "--datasets", "B", "--output", str(dest), *arguments])
    scores = json.loads(capsys.readouterr().out)
    assert list(scores["datasets"]) == ["B"] and scores["datasets"]["B"]["num_images"] == 2
    assert scores["mean"]["psnr"] == scores["datasets"]["B"]["psnr"]
    assert cv2.imread(str(dest / "B" / "a.png")).shape == (64, 80, 3)
    inputs = tmp_path / "input"
    inputs.mkdir()
    for i in range(2):
        assert cv2.imwrite(str(inputs / f"{i}.png"), np.full((13, 18, 3), 128, np.uint8))
    output = tmp_path / "output"
    main(["predict", "--input", str(inputs), "--output", str(output), "--batch-size", "2", *arguments])
    assert cv2.imread(str(output / "0.png")).shape == (26, 36, 3)
    assert sorted(p.name for p in output.iterdir()) == ["0.png", "1.png"]


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_tiling_and_mixed_batches(tmp_path: Path, sample_config: Config, scale: int) -> None:
    """Cover mixed dimensions and overlapping paths across the three scales.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        scale (int): Magnification factor.
    """
    path = tmp_path / "model.pt"
    model = initialize_model(sample_config.model, None)
    save_weights(path, model)
    single = Predictor(path, "cpu", scale=scale, batch_size=3)
    inputs = tmp_path / "lr"
    inputs.mkdir()
    rng = np.random.default_rng(31)
    for i, shape in enumerate([(17, 19), (17, 19), (20, 16)]):
        image = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
        assert cv2.imwrite(str(inputs / f"{i}.png"), image)
    single.predict(inputs, tmp_path / "sr")
    for p in inputs.iterdir():
        np.testing.assert_allclose(cv2.imread(str(tmp_path / "sr" / p.name)), single(p), atol=1, rtol=0)
    image = cv2.imread(str(inputs / "0.png"))
    tiled = Predictor(path, "cpu", scale=scale, tile_size=6, tile_overlap=24)
    np.testing.assert_allclose(tiled(image), single(image), atol=1, rtol=0)
    tiled = Predictor(path, "cpu", scale=scale, tile_size=6, tile_overlap=0)
    assert tiled(image).shape == (17 * scale, 19 * scale, 3)
    with pytest.raises(ValueError, match="overwrite"):
        single.predict(inputs, inputs)
    with pytest.raises(ValueError, match="overwrite"):
        single.predict(inputs / "0.png", path)


def test_validation_and_selected_weights(sample_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep independent PSNR/SSIM records and select the configured metric.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
        monkeypatch (pytest.MonkeyPatch): Scope patches and restore the original behavior after the test.
    """
    cfg = replace(sample_config, train=replace(sample_config.train, epochs=2), evaluation=replace(sample_config.evaluation, selection_metric="ssim"))
    values = iter([(23, 0.94), (20, 0.98)])

    def scores(*args: object, **kwargs: object) -> dict:
        """Decouple metric order from the two training steps.

        Args:
            *args (object): Positional arguments passed by the evaluator.
            **kwargs (object): Keyword arguments passed by the evaluator.

        Returns:
            dict: Metrics for the next validation epoch.
        """
        psnr, ssim = next(values)
        return {"datasets": {}, "mean": {"psnr": psnr, "ssim": ssim}}

    monkeypatch.setattr("lapsrn.engine.trainer.evaluate_batches", scores)
    run = train(cfg, device="cpu", output=tmp_path)
    assert (run / "best.pt").read_bytes() == (run / "best_ssim.pt").read_bytes()
    state = torch.load(run / "last.pt", weights_only=True)
    assert state["progress"]["best_psnr"] == 23 and state["progress"]["best_ssim"] == 0.98
    assert not torch.equal(state["best"]["psnr"]["parameters"]["conv1.0.weight"], state["best"]["ssim"]["parameters"]["conv1.0.weight"])


def test_evaluation_uses_lr_chroma(sample_config: Config, tmp_path: Path) -> None:
    """Score reconstructed Y and merge saved RGB with low-resolution chroma only.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    root = tmp_path / "chroma"
    lr = np.zeros((32, 40, 3), np.uint8)
    lr[..., 2] = 200
    gt = np.zeros((64, 80, 3), np.uint8)
    gt[..., 1] = 180
    write_shard(root, [{"filename": "x.png", "scale": 2, "degradation": "bicubic", "lr": encode_image(lr), "gt": encode_image(gt)}])
    ev = replace(sample_config.evaluation, scale=2, benchmarks=(BenchmarkSource(str(root)),))
    cfg = replace(sample_config, evaluation=ev)
    weights = tmp_path / "model.pt"
    save_weights(weights, initialize_model(cfg.model, None))
    output = tmp_path / "out"
    scores = evaluate(cfg, weights=weights, device="cpu", output=output)
    pair = BenchmarkDataset(BenchmarkSource(str(root)), cfg.evaluation)[0]
    lr_tensor, gt_tensor = pair["lr"].unsqueeze(0), pair["gt"].unsqueeze(0)
    model = load_model(weights, CPU)
    with torch.inference_mode():
        sr_y = model(rgb_to_y(lr_tensor))[0].clamp(0, 1)
    expected = merge_luma(lr_tensor, sr_y, 2)
    saved = cv2.imread(str(output / "chroma" / "x.png"))
    np.testing.assert_array_equal(saved, tensor_to_bgr(expected[0]))
    wrong = replace_luma(gt_tensor, sr_y)
    assert np.abs(saved.astype(int) - tensor_to_bgr(wrong[0]).astype(int)).max() > 5
    expected_scores = compute_psnr_ssim(sr_y, rgb_to_y(gt_tensor), 2, y_only=False, paper=False)
    assert scores["datasets"]["chroma"]["psnr"] == pytest.approx(expected_scores[0].item(), abs=1e-6)
    assert scores["datasets"]["chroma"]["ssim"] == pytest.approx(expected_scores[1].item(), abs=1e-6)
