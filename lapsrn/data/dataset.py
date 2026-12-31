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
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets.arrow_dataset import Dataset as ArrowDataset
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset, DistributedSampler, default_collate

from lapsrn.config import BenchmarkSource, Config, DatasetSource, EvaluationConfig
from lapsrn.utils.image import benchmark_pair, bgr_to_tensor, luminance_pyramid, random_crop


class _ParquetDataset(Dataset):
    """Read a complete split of numbered Parquet shards into memory-mapped Arrow tables."""

    columns: tuple[str, ...]

    def __init__(self, source: DatasetSource, columns: tuple[str, ...] | None = None) -> None:
        """Validate the split and select the columns required by its dataset.

        Args:
            source (DatasetSource): Hub repository or local snapshot and split.
            columns (tuple[str, ...] | None): Required columns. Defaults to the class attribute.

        Raises:
            FileNotFoundError: If the snapshot or the requested split is missing.
            ValueError: If the shard sequence, schema or filenames are invalid.
        """
        if columns is not None:
            self.columns = columns
        root = Path(source.dataset)
        revision = None
        if not root.is_dir():
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", source.dataset):
                raise FileNotFoundError(f"Snapshot directory not found: {root}")
            root = Path(
                snapshot_download(source.dataset, repo_type="dataset", revision=source.revision, allow_patterns=[f"data/{source.split}-*.parquet"])
            )
            revision = root.name
        elif source.revision is not None:
            raise ValueError("Omit revision for local snapshots")
        folder = Path(root, "data")
        paths = sorted(folder.glob(f"{source.split}-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No numbered Parquet shards for split {source.split!r} in {folder}")
        if "lr" in self.columns and "image" in pq.read_schema(paths[0]).names:
            self.columns = ("filename", "image")
        required = set(self.columns)
        images = required.intersection({"image", "lr", "gt"})
        digests = {}
        for index, path in enumerate(paths):
            if path.name != f"{source.split}-{index:05d}-of-{len(paths):05d}.parquet":
                raise ValueError(f"Incomplete or inconsistent shard set for {source.split} at {path}")
            schema = pq.read_schema(path)
            if missing := required.difference(schema.names):
                raise ValueError(f"{path} missing columns: {sorted(missing)}")
            for name in images:
                image = schema.field(name).type
                if not pa.types.is_struct(image) or image.get_field_index("bytes") < 0:
                    raise ValueError(f"Expected embedded {name}.bytes in {path}")
            if "scale" in required and not pa.types.is_integer(schema.field("scale").type):
                raise ValueError(f"Expected integer scale in {path}")
            with path.open("rb") as handle:
                digests[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
        self.rows = ArrowDataset.from_parquet([str(p) for p in paths], split=source.split, columns=list(self.columns), batch_size=64)
        self.names = self.rows.data.column("filename").to_pylist()
        if not self.names or any(not isinstance(n, str) or not n or "\\" in n or ".." in n.split("/") or Path(n).is_absolute() for n in self.names):
            raise ValueError(f"Invalid or empty filename list in {root}")
        self.metadata = {"dataset": source.dataset, "revision": revision, "split": source.split, "sha256": digests, "rows": len(self.names)}

    def __len__(self) -> int:
        """Count the selected rows.

        Returns:
            int: Number of samples in this partition.
        """
        return len(self.names)

    def fingerprints(self, columns: tuple[str, ...], indices: list[int]) -> set[bytes]:
        """Identify exact duplicates across splits without decoding every training image.

        Args:
            columns (tuple[str, ...]): Image columns to compare across splits.
            indices (list[int]): Selected row indices in the snapshot.

        Returns:
            set[bytes]: SHA-256 digests of the selected encoded images.
        """
        return {hashlib.sha256(self._image_bytes(column, i)).digest() for column in columns for i in indices}

    def _image_bytes(self, column: str, index: int) -> bytes:
        """Require the file payload in the snapshot, ignoring external image paths.

        Args:
            column (str): Embedded image column in the Arrow table.
            index (int): Row index in the selected split.

        Returns:
            bytes: Embedded file payload for the selected row.

        Raises:
            ValueError: If the embedded bytes are missing.
        """
        data = self.rows.data.column(column)[index].as_py()
        if not data or not data["bytes"]:
            raise ValueError(f"Missing {column} bytes for {self.names[index]}")
        return data["bytes"]

    def _decode_image(self, column: str, index: int) -> np.ndarray:
        """Decode one embedded image without extracting a file.

        Args:
            column (str): Image column to read, such as image, lr or gt.
            index (int): Row index within the selected split.

        Returns:
            np.ndarray: Unsigned 8-bit image in HWC layout and BGR channel order.

        Raises:
            ValueError: If the image bytes are missing or OpenCV cannot decode them.
        """
        name = self.names[index]
        image = cv2.imdecode(np.frombuffer(self._image_bytes(column, index), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {column} for {name}")
        return image


class TrainingDataset(Dataset):
    """Select HR originals from one or more training sources and yield repeatable random HR crops."""

    def __init__(self, config: Config) -> None:
        """Load each training source, filter its HR rows and share the epoch counter.

        Args:
            config (Config): Validated training and evaluation settings.

        Raises:
            ValueError: If a source selects no rows, has duplicate names, the wrong count or too few images for a batch.
        """
        data = config.data
        self.parts: list[_ParquetDataset] = []
        self.columns: list[str] = []
        self.selected: list[list[int]] = []
        self.samples: list[tuple[int, int]] = []
        sources_metadata: list[dict] = []
        seen_names: set[str] = set()
        for source in data.train:
            required = ("filename", "image") if source.column == "image" else ("filename", "scale", "gt")
            part = _ParquetDataset(source, required)
            if source.column == "gt":
                factors = part.rows.data.column("scale").to_pylist()
                indices = [i for i, factor in enumerate(factors) if factor == source.scale]
            else:
                indices = list(range(len(part)))
            if source.hr_prefix:
                indices = [i for i in indices if part.names[i].startswith(source.hr_prefix)]
            if not indices or source.expected_count is not None and len(indices) != source.expected_count:
                raise ValueError(f"{source.name} expected {source.expected_count or 'some'} HR images, found {len(indices)}")
            for row in indices:
                name = part.names[row].casefold()
                if name in seen_names:
                    raise ValueError("Duplicate training image name")
                seen_names.add(name)
            part_index = len(self.parts)
            self.parts.append(part)
            self.columns.append(source.column)
            self.selected.append(indices)
            self.samples.extend((part_index, row) for row in indices)
            sources_metadata.append(
                {
                    **part.metadata,
                    "column": source.column,
                    "hr_prefix": source.hr_prefix,
                    "scale": source.scale,
                    "expected_count": source.expected_count,
                    "num_images": len(indices),
                }
            )
        if len(self.samples) < data.batch_size:
            raise ValueError("Training images must fill at least one global batch")
        self.metadata = {"sources": sources_metadata, "num_images": len(self.samples)}
        self.image_size = data.image_size
        self.seed = config.train.seed
        self.epoch = torch.zeros((), dtype=torch.long)
        if data.workers:
            self.epoch.share_memory_()

    def __len__(self) -> int:
        """Count HR originals.

        Returns:
            int: Number of matching originals.
        """
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        """Sample a repeatable random HR crop for the current epoch.

        Args:
            index (int): Position within the selected HR rows.

        Returns:
            dict: RGB uint8 CHW crop and the source filename.
        """
        part_index, row = self.samples[index]
        part = self.parts[part_index]
        name = part.names[row]
        rng = random.Random(f"{self.seed}:{int(self.epoch)}:{name}")
        patch = random_crop(part._decode_image(self.columns[part_index], row), self.image_size, rng=rng)
        return {"gt": bgr_to_tensor(patch, normalize=False), "name": name}

    def fingerprints(self) -> set[bytes]:
        """Identify exact duplicates across all training sources and splits.

        Returns:
            set[bytes]: SHA-256 digests of the selected encoded training images.
        """
        digests: set[bytes] = set()
        for part, column, rows in zip(self.parts, self.columns, self.selected, strict=True):
            digests.update(part.fingerprints((column,), rows))
        return digests


class BenchmarkDataset(_ParquetDataset):
    """Read a stored integer pair or regenerate any requested pair from the HR reference."""

    columns = ("filename", "lr", "gt", "scale", "degradation")

    def __init__(self, source: BenchmarkSource, evaluation: EvaluationConfig) -> None:
        """Prefer the smallest stored scale GT for synthesized scales because it loses the fewest pixels.

        Args:
            source (BenchmarkSource): Snapshot, split and checks for this benchmark.
            evaluation (EvaluationConfig): Scale factors and pair generation policy.

        Raises:
            ValueError: If the stored pairs fail the degradation, size or filename checks.
        """
        super().__init__(source)
        self.evaluation = evaluation
        self.raw = "image" in self.columns
        if self.raw:
            self.indices = list(range(len(self.names)))
        else:
            factors = self.rows.data.column("scale").to_pylist()
            methods = self.rows.data.column("degradation").to_pylist()
            scale = min(factors) if evaluation.generate_pairs else evaluation.scale
            self.indices = [i for i, f in enumerate(factors) if f == scale]
            if any(methods[i] != source.degradation for i in self.indices):
                raise ValueError(f"{source.name} requires {source.degradation} degradation")
        if not self.indices or source.expected_count is not None and len(self) != source.expected_count:
            raise ValueError(f"{source.name} expected {source.expected_count or 'some'} pairs, found {len(self)}")
        names = [self.names[i] for i in self.indices]
        if any(Path(n).name != n or n in ("", ".", "..") for n in names) or len({n.casefold() for n in names}) != len(names):
            raise ValueError(f"Invalid or duplicate filename in {source.name}")

    def __len__(self) -> int:
        """Count image pairs at the selected scale.

        Returns:
            int: Number of selected pairs.
        """
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        """Return exactly matched RGB LR and GT tensors.

        Args:
            index (int): Index within the selected scale and degradation.

        Returns:
            dict: Aligned CHW RGB tensors in [0, 1] and their shared filename.

        Raises:
            ValueError: If image dimensions disagree with the requested scale.
        """
        row = self.indices[index]
        name = self.names[row]
        ev = self.evaluation
        gt = bgr_to_tensor(self._decode_image("image" if self.raw else "gt", row))
        if self.raw or ev.generate_pairs:
            lr, gt = benchmark_pair(gt, ev.scale)
        else:
            lr = bgr_to_tensor(self._decode_image("lr", row))
            if gt.shape[-2:] != tuple(side * ev.scale for side in lr.shape[-2:]):
                raise ValueError(f"Image size mismatch: {name}")
        return {"lr": lr, "gt": gt, "name": name}


def _initialize_worker(worker_id: int) -> None:
    """Limit each loader worker to one OpenCV thread and one PyTorch thread.

    Args:
        worker_id (int): Worker index supplied by the DataLoader.
    """
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def build_training_data(
    config: Config,
    device: torch.device,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[DataLoader, dict[str, list[dict]], dict]:
    """Build a sharded training loader and cache full-image pairs by benchmark and shape.

    Args:
        config (Config): Recipe defining the training split, validation benchmarks and batch sizes.
        device (torch.device): Target device for the batches.
        rank (int): Process index within the training group. Defaults to 0.
        world_size (int): Number of processes sharing a global batch. Defaults to 1.

    Returns:
        tuple[DataLoader, dict[str, list[dict]], dict]: Training loader, cached benchmark batches and
            identical dataset metadata on every rank.

    Raises:
        ValueError: If the global batch cannot be split evenly or the partition is too small.
    """
    data = config.data
    if not 0 <= rank < world_size or data.batch_size % world_size:
        raise ValueError("Use a valid rank and a global batch_size divisible by world_size")
    train_data = TrainingDataset(config)
    pin = device.type == "cuda"
    sampler: DistributedSampler[dict] = DistributedSampler(
        train_data,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=config.train.seed,
        drop_last=True,
    )
    training = DataLoader(
        train_data,
        batch_size=data.batch_size // world_size,
        sampler=sampler,
        num_workers=data.workers,
        persistent_workers=data.workers > 0,
        prefetch_factor=data.prefetch_factor if data.workers else None,
        multiprocessing_context="spawn" if data.workers else None,
        generator=torch.Generator().manual_seed(config.train.seed + rank),
        pin_memory=pin,
        drop_last=True,
        worker_init_fn=_initialize_worker,
    )

    validation: dict[str, list[dict]] = {}
    benchmarks = {}
    originals = train_data.fingerprints()
    for source in config.evaluation.benchmarks:
        dataset = BenchmarkDataset(source, config.evaluation)
        columns = ("image",) if dataset.raw else ("gt", "lr")
        if originals.intersection(dataset.fingerprints(columns, dataset.indices)):
            raise ValueError(f"Training images overlap with {source.name}")
        benchmarks[source.name] = {**dataset.metadata, "num_images": len(dataset)}
        # Keep every benchmark on every rank for reductions, even when this rank has no pairs.
        validation[source.name] = []
        groups: dict[torch.Size, list[dict]] = {}
        for index in range(rank, len(dataset), world_size):
            pair = dataset[index]
            groups.setdefault(pair["gt"].shape, []).append(pair)
        for group in groups.values():
            for start in range(0, len(group), data.validation_batch_size):
                batch = default_collate(group[start : start + data.validation_batch_size])
                if pin:
                    batch["gt"] = batch["gt"].pin_memory()
                    batch["lr"] = batch["lr"].pin_memory()
                validation[source.name].append(batch)
    return training, validation, {"train": train_data.metadata, "benchmarks": benchmarks}


def prepare_batch(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """Downsample HR patches into the x8 input and all three luminance targets.

    Args:
        batch (dict): Collated uint8 RGB crops and filenames.
        device (torch.device): Device on which to build the linear pyramid.

    Returns:
        dict[str, torch.Tensor]: lrx8 input plus lrx4, lrx2 and hr targets on device.
    """
    hr = batch["gt"].to(device, non_blocking=True).float().div_(255)
    return luminance_pyramid(hr)
