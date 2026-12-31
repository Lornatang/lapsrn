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
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import yaml

PRETRAINED_DIR = Path("results", "pretrained_models")
TRAIN_DIR = Path("results", "train")
SUPPORTED_SCALES = (2, 4, 8)
SCALE_TO_LEVEL = {2: 0, 4: 1, 8: 2}


def _validate_int(name: str, value: int, minimum: int = 1) -> None:
    """Require an integer in range and reject booleans.

    Args:
        name (str): Configuration field to report.
        value (int): Field value to check.
        minimum (int): Inclusive lower bound. Defaults to 1.

    Raises:
        ValueError: If the value is not an integer or is below the minimum.
    """
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def validate_scale(scale: int) -> None:
    """Check a supported LapSRN magnification factor before building a model or resizing.

    Args:
        scale (int): Integer magnification factor of 2, 4 or 8.

    Raises:
        ValueError: If the scale is not one of the supported factors.
    """
    if type(scale) is not int or scale not in SUPPORTED_SCALES:
        raise ValueError(f"Scale factor must be one of {SUPPORTED_SCALES}")


@dataclass(frozen=True)
class DatasetSource:
    """Identify one Parquet split on the Hub or in a local snapshot.

    Attributes:
        dataset (str): Hub repository ID or path to a local snapshot directory.
        split (str): Split prefix used in the Parquet filenames.
        revision (str | None): Hub commit, tag or branch. Leave unset for local snapshots.
    """

    dataset: str
    split: str = "test"
    revision: str | None = None

    def __post_init__(self) -> None:
        """Validate the source fields before resolving any files.

        Raises:
            ValueError: If the dataset, split or optional revision is invalid.
        """
        if not isinstance(self.dataset, str) or not self.dataset.strip() or Path(self.dataset).name in ("", ".."):
            raise ValueError("Expected a named dataset or snapshot")
        if not isinstance(self.split, str) or not self.split.replace("_", "").isalnum():
            raise ValueError("Invalid dataset split")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("Invalid dataset revision")

    @property
    def name(self) -> str:
        """The repository or directory basename used in evaluation reports.

        Returns:
            str: Name used in reports and saved runs.
        """
        return Path(self.dataset).name


@dataclass(frozen=True)
class TrainingSource(DatasetSource):
    """Select HR training originals from one split and image column.

    Attributes:
        column (str): Embedded image column to train on, either ``image`` or paired ``gt``.
        hr_prefix (str): Optional filename prefix that identifies the selected HR track.
        expected_count (int | None): Required number of selected originals, if specified.
        scale (int | None): Pair scale required when ``column`` is ``gt``.
    """

    column: str = "image"
    hr_prefix: str = ""
    expected_count: int | None = None
    scale: int | None = None

    def __post_init__(self) -> None:
        """Validate the split, selected column and row filters.

        Raises:
            ValueError: If the column, prefix, count or pair scale is invalid.
        """
        super().__post_init__()
        if self.column not in ("image", "gt"):
            raise ValueError("column must be image or gt")
        if not isinstance(self.hr_prefix, str):
            raise ValueError("hr_prefix must be a string")
        if self.expected_count is not None:
            _validate_int("expected_count", self.expected_count)
        if self.column == "gt":
            if self.scale is None:
                raise ValueError("gt training sources require scale")
            _validate_int("scale", self.scale, 2)
        elif self.scale is not None:
            raise ValueError("scale requires column gt")


@dataclass(frozen=True)
class BenchmarkSource(DatasetSource):
    """Define the checks applied to one paired evaluation split.

    Attributes:
        degradation (str): Required degradation label for each selected pair.
        expected_count (int | None): Required number of pairs at the chosen scale, if specified.
    """

    degradation: str = "bicubic"
    expected_count: int | None = None

    def __post_init__(self) -> None:
        """Validate the split identity and per-scale requirements.

        Raises:
            ValueError: If the degradation or pair count is invalid.
        """
        super().__post_init__()
        if not isinstance(self.degradation, str) or not self.degradation.strip():
            raise ValueError("Expected a degradation label")
        if self.expected_count is not None:
            _validate_int("expected_count", self.expected_count)


@dataclass(frozen=True)
class ModelConfig:
    """Describe LapSRN and the optional initialization for a new run.

    Attributes:
        channels (int): Feature width of the shared input and pyramid convolutions.
        num_layers (int): Convolution layers in each pyramid level before upsampling.
        initial_weights (str | None): Standalone weights for a fresh run.
    """

    channels: int = 64
    num_layers: int = 5
    initial_weights: str | None = None

    def __post_init__(self) -> None:
        """Validate feature widths, layer counts and the optional initializer.

        Raises:
            ValueError: If an architecture field or initial weight path is invalid.
        """
        for key, value in self.architecture.items():
            _validate_int(key, value)
        if self.initial_weights is not None and (not isinstance(self.initial_weights, str) or not self.initial_weights.strip()):
            raise ValueError("Invalid initial_weights")

    @property
    def architecture(self) -> dict[str, int]:
        """Arguments used to construct the network, excluding initial weights.

        Returns:
            dict[str, int]: Constructor arguments for the network.
        """
        return {name: value for name, value in asdict(self).items() if name != "initial_weights"}


@dataclass(frozen=True)
class DataConfig:
    """Select HR training originals and configure HR patch and loader sizes.

    Attributes:
        train (tuple[TrainingSource, ...]): Snapshots and selections whose originals are combined for training.
        image_size (int): Side length of an HR training patch in pixels. Must be a multiple of 8.
        batch_size (int): Global number of patches per optimizer step.
        workers (int): Loader processes per rank. Zero decodes in the training process.
        prefetch_factor (int): Batches queued by each worker.
        validation_batch_size (int): Maximum number of matching images in a validation batch.
    """

    train: tuple[TrainingSource, ...]
    image_size: int = 128
    batch_size: int = 16
    workers: int = 4
    prefetch_factor: int = 2
    validation_batch_size: int = 1

    def __post_init__(self) -> None:
        """Validate the training source, image size and loader settings.

        Raises:
            ValueError: If a source or loader field is invalid.
        """
        raw: object = self.train
        if isinstance(raw, TrainingSource):
            sources: tuple[TrainingSource, ...] = (raw,)
        elif isinstance(raw, (tuple, list)) and all(isinstance(source, TrainingSource) for source in raw):
            sources = tuple(raw)
        else:
            sources = ()
        if not sources:
            raise ValueError("Provide at least one training source")
        if len({source.name.casefold() for source in sources}) != len(sources):
            raise ValueError("Training sources must have unique names")
        object.__setattr__(self, "train", sources)
        _validate_int("image_size", self.image_size, 8)
        if self.image_size % 8:
            raise ValueError("image_size must be a positive multiple of 8")
        _validate_int("batch_size", self.batch_size)
        _validate_int("workers", self.workers, minimum=0)
        _validate_int("prefetch_factor", self.prefetch_factor)
        _validate_int("validation_batch_size", self.validation_batch_size)


@dataclass(frozen=True)
class TrainingConfig:
    """Specify the epoch budget, reproducibility and optional moving average.

    Attributes:
        epochs (int): Target number of completed epochs, including a resumed prefix.
        seed (int): Base seed for model initialization, sampling and augmentation.
        ema_decay (float | None): Exponential decay or None to evaluate the current network.
        ema_buffers (bool): Average running statistics along with the parameters.
        amp (bool): Enable mixed precision on CUDA during training.
        log_interval (int): Number of global steps between loss reports.
    """

    epochs: int = 150
    seed: int = 0
    ema_decay: float | None = None
    ema_buffers: bool = False
    amp: bool = True
    log_interval: int = 100

    def __post_init__(self) -> None:
        """Validate epoch counts, logging frequency and EMA settings.

        Raises:
            ValueError: If a training field is invalid.
        """
        _validate_int("epochs", self.epochs)
        if type(self.amp) is not bool:
            raise ValueError("amp must be boolean")
        _validate_int("seed", self.seed, minimum=0)
        _validate_int("log_interval", self.log_interval)
        if self.ema_decay is not None and (type(self.ema_decay) not in (int, float) or not isfinite(self.ema_decay) or not 0 <= self.ema_decay < 1):
            raise ValueError("ema_decay must be in [0, 1) or null")
        if type(self.ema_buffers) is not bool:
            raise ValueError("ema_buffers must be true or false")


@dataclass(frozen=True)
class OptimizerConfig:
    """Configure SGD or Adam and its epoch-based learning rate schedule.

    Attributes:
        name (str): Optimizer name, either sgd or adam.
        lr (float): Base learning rate.
        momentum (float): Momentum used by SGD.
        weight_decay (float): Optional L2 penalty.
        nesterov (bool): Whether SGD uses Nesterov momentum.
        betas (tuple[float, float]): Exponential decay rates for the two Adam moments.
        eps (float): Constant added to the denominator in the Adam update.
        milestones (tuple[int, ...]): Epochs at which to multiply the learning rate by gamma.
        gamma (float): Learning rate multiplier at each milestone.
    """

    name: str = "sgd"
    lr: float = 1e-4
    momentum: float = 0.9
    weight_decay: float = 1e-4
    nesterov: bool = False
    betas: tuple[float, float] = (0.9, 0.99)
    eps: float = 1e-8
    milestones: tuple[int, ...] = (50, 100)
    gamma: float = 0.1

    def __post_init__(self) -> None:
        """Require valid optimizer parameters and an increasing learning rate schedule.

        Raises:
            ValueError: If an optimizer field or milestone is invalid.
        """
        if self.name not in ("sgd", "adam"):
            raise ValueError("name must be sgd or adam")
        for key, value in (("lr", self.lr), ("eps", self.eps), ("gamma", self.gamma)):
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {key}")
        if type(self.momentum) not in (int, float) or not isfinite(self.momentum) or not 0 <= self.momentum < 1:
            raise ValueError("Invalid momentum")
        if type(self.weight_decay) not in (int, float) or not isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Invalid weight_decay")
        if type(self.nesterov) is not bool or (self.nesterov and self.momentum == 0):
            raise ValueError("nesterov requires a positive momentum")
        if not isinstance(self.betas, tuple) or len(self.betas) != 2:
            raise ValueError("betas must contain two values")
        if any(type(beta) not in (int, float) or not isfinite(beta) or not 0 <= beta < 1 for beta in self.betas):
            raise ValueError("betas must be in [0, 1)")
        if not isinstance(self.milestones, tuple) or tuple(sorted(set(self.milestones))) != self.milestones:
            raise ValueError("Expected increasing milestones")
        for epoch in self.milestones:
            _validate_int("milestones", epoch)


@dataclass(frozen=True)
class LossConfig:
    """Set the deep-supervision Charbonnier loss weight and stability constant.

    Attributes:
        pixel (float): Multiplier applied to the sum of the three pyramid reconstruction terms.
        epsilon (float): Positive stability constant inside the square root.
    """

    pixel: float = 1.0
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        """Reject a nonfinite, disabled loss weight or invalid epsilon.

        Raises:
            ValueError: If the loss weight or epsilon is invalid.
        """
        if type(self.pixel) not in (int, float) or not isfinite(self.pixel) or self.pixel <= 0:
            raise ValueError("Invalid pixel loss weight")
        if type(self.epsilon) not in (int, float) or not isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("Invalid loss epsilon")


@dataclass(frozen=True)
class EvaluationConfig:
    """Configure benchmark, geometry, scoring and checkpoint selection settings.

    Attributes:
        benchmarks (tuple[BenchmarkSource, ...]): Datasets with equal weight in the reported mean.
        scale (int): Supported magnification factor of 2, 4 or 8 for all benchmarks.
        paper (bool): Regenerate pairs and quantize predictions at every scale.
        selection_metric (str): Maximize mean PSNR or SSIM.
    """

    benchmarks: tuple[BenchmarkSource, ...]
    scale: int = 4
    paper: bool = False
    selection_metric: str = "psnr"

    def __post_init__(self) -> None:
        """Validate benchmark identities, metric selection and scale.

        Raises:
            ValueError: If a benchmark, metric or scale is invalid.
        """
        validate_scale(self.scale)
        if type(self.paper) is not bool:
            raise ValueError("paper must be boolean")
        if not self.benchmarks or not all(isinstance(source, BenchmarkSource) for source in self.benchmarks):
            raise ValueError("Provide at least one benchmark")
        if len({source.name.casefold() for source in self.benchmarks}) != len(self.benchmarks):
            raise ValueError("Benchmarks must have unique names")
        if self.selection_metric not in ("psnr", "ssim"):
            raise ValueError("selection_metric must be psnr or ssim")

    @property
    def generate_pairs(self) -> bool:
        """Generate LR pairs for the paper protocol.

        Returns:
            bool: True when evaluation generates LR images from HR originals.
        """
        return self.paper


@dataclass(frozen=True)
class Config:
    """Combine validated settings for one training or evaluation recipe.

    Attributes:
        model (ModelConfig): Architecture and initialization.
        data (DataConfig): Training sources, patch sampling and batching.
        train (TrainingConfig): Runtime settings and target epoch.
        optimizer (OptimizerConfig): Optimizer and learning rate schedule settings.
        loss (LossConfig): Charbonnier loss weight and epsilon.
        evaluation (EvaluationConfig): Checkpoint selection and benchmark settings.
    """

    data: DataConfig
    evaluation: EvaluationConfig
    model: ModelConfig = ModelConfig()
    train: TrainingConfig = TrainingConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    loss: LossConfig = LossConfig()

    @property
    def name(self) -> str:
        """Use the same recipe name for runs and the released model.

        Returns:
            str: Name used in reports and saved runs.
        """
        return "lapsrn"

    def build_resume_settings(self) -> dict:
        """Collect the settings that must match when resuming a run.

        Returns:
            dict: Recipe fields that affect the training state or checkpoint selection.
                The target epoch, logging, I/O settings and initial weights may change between invocations.
        """
        settings = asdict(self)
        for section, name in (
            ("model", "initial_weights"),
            ("train", "epochs"),
            ("train", "log_interval"),
            ("data", "workers"),
            ("data", "prefetch_factor"),
            ("data", "validation_batch_size"),
        ):
            del settings[section][name]
        return settings


def load_config(path: Config | str | Path = "lapsrn") -> Config:
    """Load a nested YAML recipe or reuse an existing configuration.

    Args:
        path (Config | str | Path): Validated configuration, built-in recipe name or path to a YAML file.
            Defaults to lapsrn.

    Returns:
        Config: Recipe with defaults applied and cross-section constraints checked.

    Raises:
        OSError: If the recipe cannot be read.
        yaml.YAMLError: If the file contains malformed YAML.
        ValueError: If the top level is not a mapping or a recipe field is unknown or invalid.
    """
    if isinstance(path, Config):
        return path
    recipe = Path(path)
    if not recipe.suffix and recipe.name == str(path) and not recipe.is_file():
        recipe = Path(__file__).with_name("configs") / f"{recipe.name}.yaml"
    values = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    try:
        data = values.pop("data")
        train = data["train"]
        if isinstance(train, dict):
            train = [train]
        if not isinstance(train, list) or not train:
            raise ValueError("data.train must be a non-empty list of training sources")
        data["train"] = tuple(TrainingSource(**item) for item in train)
        evaluation = values.pop("evaluation")
        evaluation["benchmarks"] = tuple(BenchmarkSource(**item) for item in evaluation["benchmarks"])
        optimizer = values.pop("optimizer", {})
        if "betas" in optimizer:
            optimizer["betas"] = tuple(optimizer["betas"])
        if "milestones" in optimizer:
            optimizer["milestones"] = tuple(optimizer["milestones"])
        return Config(
            model=ModelConfig(**values.pop("model", {})),
            data=DataConfig(**data),
            train=TrainingConfig(**values.pop("train", {})),
            optimizer=OptimizerConfig(**optimizer),
            loss=LossConfig(**values.pop("loss", {})),
            evaluation=EvaluationConfig(**evaluation),
            **values,
        )
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"Invalid recipe {path}: {error}") from error
