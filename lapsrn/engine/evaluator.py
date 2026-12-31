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
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import cast

import torch
from torch import nn
from torch.utils.data import DataLoader

from lapsrn.config import BenchmarkSource, Config, load_config
from lapsrn.data.dataset import BenchmarkDataset
from lapsrn.metrics.quality import EvaluationResult, compute_psnr_ssim
from lapsrn.models.networks import LapSRN
from lapsrn.utils.checkpoint import load_model
from lapsrn.utils.files import WEIGHTS
from lapsrn.utils.image import merge_luma, rgb_to_y, save_image, tensor_to_bgr

from .runtime import reduce_sum, select_device


@torch.inference_mode()
def evaluate_batches(
    model: nn.Module,
    loaders: Mapping[str, Iterable[dict]],
    config: Config,
    device: torch.device,
    output: Path | None = None,
    distributed: bool = False,
) -> EvaluationResult:
    """Measure luminance quality for a model in evaluation mode.

    Each dataset contributes equally to the overall mean, regardless of its
    image count. Predictions are reconstructed in luminance and scored against
    BT.601 luminance references. Saving predictions merges the reconstructed
    luminance with bicubic-upsampled low-resolution chroma.

    Args:
        model (nn.Module): LapSRN model on the evaluation device.
        loaders (Mapping[str, Iterable[dict]]): Named batches of LR inputs, GT targets and filenames.
        config (Config): Recipe specifying the scale, border crop and pair generation policy.
        device (torch.device): Device for the image batches and score accumulators.
        output (Path | None, optional): Parent directory for per-dataset predictions. Defaults to None.
        distributed (bool, optional): Sum each benchmark scores and counts across disjoint rank partitions. Defaults to False.

    Returns:
        EvaluationResult: Per-dataset counts and scores plus the mean of each metric.

    Raises:
        ValueError: If a loader is empty, a score is non-finite or a pair is invalid.
    """
    model.eval()
    ev = config.evaluation
    scale = ev.scale
    metrics = ["psnr", "ssim"]
    datasets = {}
    for name, loader in loaders.items():
        totals = torch.zeros(len(metrics) + 1, device=device, dtype=torch.float64)
        count = 0
        for batch in loader:
            lr = batch["lr"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            sr_y = cast(LapSRN, model).forward_at(rgb_to_y(lr), scale).clamp_(0, 1)
            gt_y = rgb_to_y(gt)
            scores = list(compute_psnr_ssim(sr_y, gt_y, scale, y_only=False, paper=ev.generate_pairs))
            totals[:-1] += torch.stack(scores).sum(dim=1, dtype=torch.float64)
            count += len(sr_y)
            if output:
                saved_y = sr_y.mul(255).round().div(255) if ev.generate_pairs else sr_y
                reconstructed = merge_luma(lr, saved_y, scale)
                for filename, image in zip(batch["name"], reconstructed, strict=True):
                    save_image(Path(output, name, filename), tensor_to_bgr(image))
        totals[-1] = count
        if distributed:
            totals = reduce_sum(totals)
        totals = totals.cpu()
        count = int(totals[-1].item())
        if not count or not torch.isfinite(totals).all():
            raise ValueError(f"Empty or non-finite scores for {name}")
        datasets[name] = dict(zip(metrics, (totals[:-1] / count).tolist(), strict=True), num_images=count)
    mean = {key: fmean(scores[key] for scores in datasets.values()) for key in metrics}
    return {"datasets": datasets, "mean": mean}


def evaluate(
    config: Config | str | Path = "lapsrn",
    weights: str | Path | None = None,
    device: str = "auto",
    output: str | Path | None = None,
    *,
    datasets: list[str] | None = None,
    scale: int | None = None,
    paper: bool | None = None,
) -> EvaluationResult:
    """Evaluate LapSRN on stored pairs or synthesize LR images at the requested scale.

    Args:
        config (Config | str | Path, optional): Validated recipe or path to a YAML file. Defaults to lapsrn.
        weights (str | Path | None, optional): Model weights. Defaults to the verified pretrained file in the pretrained model directory.
        device (str, optional): CPU, CUDA device or automatic device selection. Defaults to auto.
        output (str | Path | None, optional): Directory for reconstructed images, grouped by benchmark name. Defaults to None.
        datasets (list[str] | None, optional): Configured names, Hub IDs or local snapshots. Defaults to all benchmarks in the recipe.
        scale (int | None, optional): Supported magnification factor of 2, 4 or 8. Defaults to the recipe.
        paper (bool | None, optional): Generate aligned pairs and quantize outputs even for stored integer scales.

    Returns:
        EvaluationResult: Image counts, quality scores and equally weighted benchmark means.

    Raises:
        FileNotFoundError: If the requested weights or local split cannot be found.
        ValueError: If a scale is invalid, a benchmark fails validation or architecture disagrees with the recipe.
    """
    recipe = load_config(config)
    ev = recipe.evaluation
    recipe = replace(
        recipe,
        evaluation=replace(
            ev,
            scale=scale if scale is not None else ev.scale,
            paper=ev.paper if paper is None else paper,
        ),
    )
    if datasets is not None:
        sources = {src.name: src for src in recipe.evaluation.benchmarks}
        sources.update({src.dataset: src for src in recipe.evaluation.benchmarks})
        selected = tuple(sources.get(name) or BenchmarkSource(name) for name in datasets)
        recipe = replace(recipe, evaluation=replace(recipe.evaluation, benchmarks=selected))
    target = select_device(device)
    model = load_model(weights or WEIGHTS, target)
    if model.architecture != recipe.model.architecture:
        raise ValueError("Model architecture does not match the recipe")
    loaders = {}
    for src in recipe.evaluation.benchmarks:
        if output and Path(src.dataset).is_dir() and Path(output, src.name).resolve().is_relative_to(Path(src.dataset).resolve()):
            raise ValueError("Evaluation output cannot overwrite inputs")
        loaders[src.name] = DataLoader(BenchmarkDataset(src, recipe.evaluation), batch_size=1)
    return evaluate_batches(model, loaders, recipe, target, Path(output) if output else None)
