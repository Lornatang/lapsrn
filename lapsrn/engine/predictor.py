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
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from lapsrn.config import SCALE_TO_LEVEL, validate_scale
from lapsrn.utils.checkpoint import load_model
from lapsrn.utils.files import WEIGHTS
from lapsrn.utils.image import bgr_to_tensor, merge_luma, rgb_to_y, save_image, tensor_to_bgr

from .runtime import select_device

IMAGE_SUFFIXES = {".bmp", ".png", ".jpeg", ".jpg", ".tiff", ".tif", ".webp", ".ppm", ".pgm", ".jp2"}


class Predictor:
    """Reuse a model for OpenCV arrays, single files and image folders.

    Attributes:
        model (torch.nn.Module): Model in evaluation mode.
        device (torch.device): Device used for inference.
        scale (int): Supported magnification factor.
        batch_size (int): Maximum number of folder images considered for one batch.
        tile_size (int | None): Tile side length in input pixels, or None for full images.
        tile_overlap (int): Number of context pixels included on each tile edge.
    """

    def __init__(
        self,
        weights: str | Path = WEIGHTS,
        device: str = "auto",
        *,
        scale: int = 4,
        batch_size: int = 1,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
    ):
        """Load the network once for files, folders and OpenCV arrays.

        Args:
            weights (str | Path, optional): Released weights or a standalone trained model. Defaults to the pretrained model path.
            device (str, optional): CPU, CUDA or automatic selection. Defaults to auto.
            scale (int, optional): Supported magnification factor of 2, 4 or 8. Defaults to 4.
            batch_size (int, optional): Maximum number of folder images per batch. Defaults to 1.
            tile_size (int | None, optional): Size of each tile central LR region. Defaults to None.
            tile_overlap (int | None, optional): Context on each side in LR pixels. Defaults to None.

        Raises:
            ValueError: If the scale is unsupported or tiling and batch settings are invalid.
        """
        validate_scale(scale)
        self.scale = scale
        self.weights = Path(weights)
        if type(batch_size) is not int or batch_size < 1 or (tile_size is not None and (type(tile_size) is not int or tile_size < 1)):
            raise ValueError("batch_size and tile_size must be positive integers")
        if tile_overlap is not None and (tile_size is None or type(tile_overlap) is not int or tile_overlap < 0):
            raise ValueError("tile_overlap requires tile_size and a non-negative integer")
        self.batch_size = batch_size
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap if tile_overlap is not None else 32
        self.device = select_device(device)
        self.model = load_model(self.weights, self.device)

    @torch.inference_mode()
    def _predict_batch(self, images: list[torch.Tensor]) -> list[np.ndarray]:
        """Run matching shapes together and convert luminance predictions to BGR arrays.

        Args:
            images (list[torch.Tensor]): Equal-size CHW RGB inputs in [0, 1].

        Returns:
            list[np.ndarray]: Decoded uint8 BGR predictions matching the input order.
        """
        batch = torch.stack(images).to(self.device)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            output = self.model(rgb_to_y(batch))
        sr_y = output[SCALE_TO_LEVEL[self.scale]].float().clamp_(0, 1)
        reconstructed = merge_luma(batch, sr_y, self.scale)
        return [tensor_to_bgr(image) for image in reconstructed]

    def __call__(self, image: np.ndarray | Path) -> np.ndarray:
        """Upscale a uint8 BGR image, optionally stitching aligned tiles.

        Args:
            image (np.ndarray | Path): One 8-bit HWC BGR image or a path to decode.

        Returns:
            np.ndarray: Upscaled uint8 BGR image, with tiled regions stitched when enabled.
        """
        tensor = bgr_to_tensor(image)
        height, width = tensor.shape[-2:]
        size, margin, scale = self.tile_size, self.tile_overlap, self.scale
        if size is None or max(height, width) <= size:
            return self._predict_batch([tensor])[0]
        result = np.empty((height * scale, width * scale, 3), dtype=np.uint8)
        for y in range(0, height, size):
            for x in range(0, width, size):
                top, left = max(0, y - margin), max(0, x - margin)
                bottom, right = min(height, y + size), min(width, x + size)
                tile = tensor[:, top : min(height, bottom + margin), left : min(width, right + margin)]
                sr = self._predict_batch([tile])[0]
                result[y * scale : bottom * scale, x * scale : right * scale] = sr[
                    (y - top) * scale : (bottom - top) * scale, (x - left) * scale : (right - left) * scale
                ]
        return result

    def predict(self, source: str | Path, output: str | Path) -> None:
        """Upscale one file or a folder of images.

        Args:
            source (str | Path): Input file or directory.
            output (str | Path): Output file or corresponding directory.

        Raises:
            ValueError: If the source and output resolve to the same path, the input
                folder contains no supported files or an image cannot be read.
            OSError: If the output cannot be written.
        """
        source, output = Path(source), Path(output)
        if output.resolve() in {source.resolve(), self.weights.resolve()}:
            raise ValueError("Output cannot overwrite an input")
        if not source.is_dir():
            save_image(output, self(source))
            return

        paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"Image directory is empty: {source}")
        if self.tile_size is not None or self.batch_size == 1:
            for path in paths:
                save_image(Path(output, path.name), self(path))
            return

        for batch in batched(paths, self.batch_size, strict=False):
            groups: dict[torch.Size, list[tuple[Path, torch.Tensor]]] = {}
            for path in batch:
                tensor = bgr_to_tensor(path)
                groups.setdefault(tensor.shape, []).append((path, tensor))
            for group in groups.values():
                outputs = self._predict_batch([tensor for _, tensor in group])
                for (path, _), result in zip(group, outputs, strict=True):
                    save_image(Path(output, path.name), result)
