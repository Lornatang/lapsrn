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
from dataclasses import asdict, replace

import pytest
import yaml

from lapsrn.config import BenchmarkSource, ModelConfig, load_config, validate_scale


def test_recipe_defaults():
    """Pin the training protocol and Hub snapshots."""
    cfg = load_config()
    assert (cfg.data.train.dataset, cfg.data.hr_prefix, cfg.data.expected_count) == ("ChangyuLiu/DIV2K", "DIV2K_train_HR/", 800)
    assert (cfg.train.epochs, cfg.data.batch_size, cfg.data.image_size) == (150, 16, 128)
    assert cfg.train.ema_decay is None and cfg.train.amp
    assert (cfg.model.channels, cfg.model.num_layers) == (64, 5)
    assert cfg.model.architecture == ModelConfig().architecture
    assert (cfg.optimizer.name, cfg.optimizer.lr, cfg.optimizer.momentum, cfg.optimizer.weight_decay) == ("sgd", 1e-4, 0.9, 1e-4)
    assert (cfg.optimizer.betas, cfg.optimizer.milestones, cfg.optimizer.gamma) == ((0.9, 0.99), (50, 100), 0.1)
    assert (cfg.loss.pixel, cfg.loss.epsilon) == (1.0, 1e-6)
    assert [s.name for s in cfg.evaluation.benchmarks] == ["Set5", "Set14", "BSD100", "Urban100"]
    assert all(len(s.revision) == 40 for s in (cfg.data.train, *cfg.evaluation.benchmarks))
    assert cfg.evaluation.scale == 4 and not cfg.evaluation.generate_pairs
    assert cfg.name == "lapsrn"


def test_supported_scales_and_pair_generation():
    """Accept 2x, 4x and 8x, generating pairs only for 8x or the paper flag."""
    for scale in (2, 4, 8):
        validate_scale(scale)
    for scale in (0, 1, 3, 16, -2, 2.0, True, None):
        with pytest.raises(ValueError, match="Scale"):
            validate_scale(scale)
    ev = load_config().evaluation
    assert not replace(ev, scale=2).generate_pairs and not replace(ev, scale=4).generate_pairs
    assert replace(ev, scale=8).generate_pairs and replace(ev, scale=2, paper=True).generate_pairs


def test_recipe_round_trip(tmp_path, sample_config):
    """Read all YAML sections, rejecting stale fields and unknown keys.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    path = tmp_path / "run.yaml"
    data = asdict(sample_config)
    path.write_text(yaml.safe_dump(data))
    assert load_config(path) == sample_config
    for invalid in ({"training": {}}, {"model": {"scale": 4}}, {"data": {}}, {"optimizer": {"milestones": [3, 3]}}, {"evaluation": None}):
        path.write_text(yaml.safe_dump(data | invalid))
        with pytest.raises(ValueError, match="Invalid recipe"):
            load_config(path)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("train", "amp", "no"),
        ("train", "epochs", True),
        ("train", "epochs", 0),
        ("train", "seed", -1),
        ("train", "ema_decay", 1.0),
        ("train", "ema_buffers", "no"),
        ("data", "workers", -1),
        ("data", "batch_size", 0),
        ("data", "image_size", 10),
        ("data", "image_size", 0),
        ("data", "hr_prefix", 1),
        ("model", "num_layers", 0),
        ("model", "channels", 0),
        ("model", "initial_weights", " "),
        ("optimizer", "name", "rmsprop"),
        ("optimizer", "lr", float("nan")),
        ("optimizer", "momentum", 1.0),
        ("optimizer", "weight_decay", -1.0),
        ("optimizer", "betas", (1.0, 0.9)),
        ("optimizer", "eps", 0),
        ("optimizer", "milestones", (2, 1)),
        ("optimizer", "gamma", 0),
        ("loss", "pixel", 0),
        ("loss", "epsilon", 0),
        ("evaluation", "scale", 3),
        ("evaluation", "scale", 4.0),
        ("evaluation", "paper", "no"),
        ("evaluation", "selection_metric", "unknown"),
        ("evaluation", "benchmarks", (BenchmarkSource("x/A"), BenchmarkSource("a"))),
    ],
)
def test_invalid_recipe(section, field, value):
    """Reject invalid values before loading weights or data.

    Args:
        section (str): Recipe section to update.
        field (str): Field under validation.
        value (object): Invalid value for the chosen field.
    """
    with pytest.raises(ValueError):
        replace(getattr(load_config(), section), **{field: value})


def test_nesterov_requires_momentum():
    """Reject Nesterov momentum when the momentum factor is zero."""
    with pytest.raises(ValueError, match="nesterov"):
        replace(load_config().optimizer, nesterov=True, momentum=0.0)


def test_resume_settings(sample_config):
    """Allow only operational changes and a new epoch target.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = sample_config
    other = replace(
        cfg, train=replace(cfg.train, epochs=3, log_interval=4), data=replace(cfg.data, workers=1), model=replace(cfg.model, initial_weights="x.pt")
    )
    assert cfg.build_resume_settings() == other.build_resume_settings()
    assert cfg.build_resume_settings() != replace(cfg, evaluation=replace(cfg.evaluation, scale=4)).build_resume_settings()
    assert cfg.build_resume_settings() != replace(cfg, optimizer=replace(cfg.optimizer, lr=0.02)).build_resume_settings()
