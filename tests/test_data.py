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
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import encode_image, make_image_pair, write_shard

from lapsrn.config import BenchmarkSource
from lapsrn.data.dataset import BenchmarkDataset, TrainingDataset, build_training_data, prepare_batch


def test_training_batches(sample_config):
    """Check deterministic crops and the linear luminance pyramid.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    loader, valid, meta = build_training_data(sample_config, torch.device("cpu"))
    assert meta["train"]["num_images"] == 3 and len(valid["B"]) == 2 and len(valid["A"]) == 1
    first = next(iter(loader))
    torch.testing.assert_close(first["gt"], next(iter(loader))["gt"])
    assert first["gt"].shape == (2, 3, 32, 32) and first["gt"].dtype == torch.uint8
    prepared = prepare_batch(first, torch.device("cpu"))
    assert prepared["lrx8"].shape == (2, 1, 4, 4)
    assert prepared["lrx4"].shape == (2, 1, 8, 8)
    assert prepared["lrx2"].shape == (2, 1, 16, 16)
    assert prepared["hr"].shape == (2, 1, 32, 32)
    assert prepared["hr"].min() >= 16 / 255 - 1e-6 and prepared["hr"].max() <= 235 / 255 + 1e-6


def test_distributed_partition(sample_config):
    """Give ranks unique rows, the same shape and full metadata, including empty validation partitions.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    parts = [build_training_data(sample_config, torch.device("cpu"), rank=r, world_size=2) for r in range(2)]
    assert parts[0][2] == parts[1][2] and not parts[1][1]["A"]
    assert len(parts[1][1]["B"]) == 1
    for a, b in zip(parts[0][0], parts[1][0], strict=True):
        assert a["name"] != b["name"] and a["gt"].shape == b["gt"].shape
    with pytest.raises(ValueError, match="divisible"):
        build_training_data(sample_config, torch.device("cpu"), world_size=3)


def test_overlap_and_track_filter(sample_config):
    """Reject identical bytes across splits, missing HR tracks and duplicate names.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = sample_config
    with pytest.raises(ValueError, match="HR images"):
        TrainingDataset(replace(cfg, data=replace(cfg.data, hr_prefix="missing/")))
    path = Path(cfg.data.train.dataset)
    rows = [{"filename": f"{i}.png", "image": make_image_pair(value=127)["gt"]} for i in range(2)]
    write_shard(path, rows, "validation-00000-of-00001.parquet")
    with pytest.raises(ValueError, match="overlap"):
        build_training_data(cfg, torch.device("cpu"))
    duplicate = [{"filename": "same.png", "image": encode_image(np.zeros((40, 40, 3), np.uint8))} for _ in range(2)]
    other = Path(cfg.data.train.dataset).parent / "duplicates"
    write_shard(other, duplicate, "validation-00000-of-00001.parquet")
    with pytest.raises(ValueError):
        TrainingDataset(replace(cfg, data=replace(cfg.data, train=replace(cfg.data.train, dataset=str(other)))))


def test_select_or_generate_pairs(sample_config, tmp_path):
    """Use stored 2x/4x pairs and generate 8x pairs from the smallest stored reference.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    ev = sample_config.evaluation
    source = ev.benchmarks[0]
    pair = BenchmarkDataset(source, ev)[0]
    assert pair["lr"].shape == (3, 32, 40) and pair["gt"].shape == (3, 64, 80)
    stored_four = replace(ev, scale=4)
    assert BenchmarkDataset(source, stored_four)[0]["lr"].shape == (3, 32, 40)
    generated = BenchmarkDataset(source, replace(ev, scale=8))[0]
    assert generated["lr"].shape == (3, 8, 10) and generated["gt"].shape == (3, 64, 80)
    paper = BenchmarkDataset(source, replace(ev, scale=2, paper=True))[0]
    assert paper["lr"].shape == (3, 32, 40) and paper["gt"].shape == (3, 64, 80)
    for row in [{"filename": "x.png", "image": encode_image(np.zeros((64, 80, 3), np.uint8))}, make_image_pair()]:
        root = tmp_path / ("raw" if "image" in row else "paired")
        write_shard(root, [row])
        for scale in (2, 8):
            sample = BenchmarkDataset(BenchmarkSource(str(root)), replace(ev, scale=scale))[0]
            assert sample["gt"].shape == (3, 64, 80)
            assert sample["lr"].shape == (3, 64 // scale, 80 // scale)


@pytest.mark.parametrize("problem", ["shard", "names", "size", "degradation", "scale", "count", "bytes", "traversal"])
def test_invalid_benchmarks(problem, tmp_path, sample_config):
    """Require complete shards, unambiguous names and decodable, aligned images.

    Args:
        problem (str): Defect introduced into the synthetic benchmark.
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    row = make_image_pair()
    if problem == "size":
        row["gt"] = make_image_pair(scale=4)["gt"]
    elif problem == "bytes":
        row["lr"]["bytes"] = b"invalid"
    elif problem == "traversal":
        row["filename"] = "../a.png"
    elif problem == "scale":
        row["scale"] = 2.0
    elif problem == "degradation":
        row["degradation"] = "unknown"
    rows = [row, row] if problem == "names" else [row]
    write_shard(tmp_path, rows, "test-00000-of-00002.parquet" if problem == "shard" else "test-00000-of-00001.parquet")
    source = BenchmarkSource(str(tmp_path), expected_count=2 if problem == "count" else None)
    with pytest.raises(ValueError):
        BenchmarkDataset(source, sample_config.evaluation)[0]


def test_training_epoch_changes_crops(sample_config):
    """Use the shared epoch counter to vary deterministic crops.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    dataset = TrainingDataset(sample_config)
    first = dataset[0]["gt"]
    dataset.epoch.fill_(1)
    second = dataset[0]["gt"]
    assert not torch.equal(first, second)
