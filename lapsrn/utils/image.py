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
import math
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from lapsrn.config import validate_scale


def _axis_sizes(length: int, factor: int) -> tuple[int, int]:
    """Crop to an integer ratio before resizing, then trim to an even LR extent for evaluation.

    Args:
        length (int): Size of the source axis in pixels.
        factor (int): Integer magnification factor for this axis.

    Returns:
        tuple[int, int]: LR extent before and after trimming to the even evaluation grid.

    Raises:
        ValueError: If the reference cannot fit a single aligned pair.
    """
    low = length // factor
    even = low // 2 * 2
    if not even:
        raise ValueError(f"Image too small for scale {factor}")
    return low, even


@lru_cache(maxsize=128)
def _bicubic_kernel(length: int, output: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a widened Keys cubic filter at half-pixel centers with symmetric boundaries.

    Args:
        length (int): Size of the source axis in pixels.
        output (int): Requested number of samples on this axis.
        device (torch.device): Device on which to place the result.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Normalized filter weights and reflected indices for each output sample.
    """
    ratio = length / output
    centers = (torch.arange(output, dtype=torch.float64) + 0.5) * ratio - 0.5
    radius = math.ceil(2 * ratio)
    taps = centers.floor().long()[:, None] + torch.arange(1 - radius, radius + 1)
    x = (taps - centers[:, None]).abs() / ratio
    weights = torch.where(x <= 1, 1.5 * x**3 - 2.5 * x**2 + 1, -0.5 * x**3 + 2.5 * x**2 - 4 * x + 2)
    weights[x >= 2] = 0
    folded = taps % (2 * length)
    indices = torch.minimum(folded, 2 * length - 1 - folded)
    return (weights / weights.sum(1, keepdim=True)).float().to(device), indices.to(device)


def benchmark_pair(gt: torch.Tensor, scale: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a MATLAB-style bicubic LR/GT pair with an aligned test crop on each axis.

    Args:
        gt (torch.Tensor): Full CHW RGB reference in [0, 1].
        scale (int): Supported integer magnification factor.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Quantized LR input and aligned GT reference in CHW order.

    Raises:
        ValueError: If the factor is unsupported or the reference is too small.
    """
    validate_scale(scale)
    h, even_h = _axis_sizes(gt.size(-2), scale)
    w, even_w = _axis_sizes(gt.size(-1), scale)
    lr = bicubic_downsample(gt[..., : h * scale, : w * scale], h, w)
    return lr[..., :even_h, :even_w], gt[..., : even_h * scale, : even_w * scale]


def bgr_to_tensor(bgr: np.ndarray | Path, *, normalize: bool = True) -> torch.Tensor:
    """Convert a BGR array or image file to a CHW RGB tensor.

    Args:
        bgr (np.ndarray | Path): Unsigned 8-bit HWC image in BGR order or a path to decode.
        normalize (bool): Scale to [0, 1]. Disable to defer conversion until after batching. Defaults to True.

    Returns:
        torch.Tensor: RGB image in CHW order, as normalized float32 or original uint8.

    Raises:
        ValueError: If OpenCV cannot decode the file or the input is not an 8-bit HWC image with three channels.
    """
    if isinstance(bgr, Path):
        image = cv2.imread(str(bgr), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {bgr}")
        bgr = image
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected an 8-bit BGR image")
    rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    return rgb.float().div_(255) if normalize else rgb


def bicubic_downsample(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Antialias images along each axis and quantize LR pixels to 8-bit levels.

    Args:
        image (torch.Tensor): CHW or NCHW tensor in [0, 1].
        height (int): Requested output height in pixels.
        width (int): Requested output width in pixels.

    Returns:
        torch.Tensor: LR tensor with the same leading dimensions, quantized to 8-bit levels in [0, 1].

    Raises:
        ValueError: If either output axis is empty or larger than its input.
    """
    if not (0 < height <= image.size(-2) and 0 < width <= image.size(-1)):
        raise ValueError("Expected nonempty downsampling dimensions")
    for size in (height, width):
        image = image.transpose(-1, -2)
        if image.size(-1) != size:
            weights, indices = _bicubic_kernel(image.size(-1), size, image.device)
            image = (image[..., indices] * weights).sum(-1)
    return image.mul(255).round().clamp_(0, 255).div_(255)


def bicubic_upsample(image: torch.Tensor, scale: int) -> torch.Tensor:
    """Resize a normalized CHW image or NCHW batch by a supported integer factor.

    Args:
        image (torch.Tensor): Normalized image tensor.
        scale (int): Supported magnification factor.

    Returns:
        torch.Tensor: Resized image clipped to [0, 1].

    Raises:
        ValueError: If the factor is unsupported or the input is not CHW or NCHW.
    """
    validate_scale(scale)
    single = image.ndim == 3
    tensor = image.unsqueeze(0) if single else image
    if tensor.ndim != 4:
        raise ValueError("Expected a CHW image or NCHW batch")
    size = (tensor.size(-2) * scale, tensor.size(-1) * scale)
    result = F.interpolate(tensor, size=size, mode="bicubic", align_corners=False).clamp_(0, 1)
    return result.squeeze(0) if single else result


def luminance_pyramid(hr: torch.Tensor) -> dict[str, torch.Tensor]:
    """Build the x8 luminance input and x2, x4 and x8 deep-supervision targets.

    The HR RGB patch is bicubically downsampled in RGB space and every level is then
    converted to BT.601 limited-range luminance, matching the legacy training pipeline.

    Args:
        hr (torch.Tensor): NCHW RGB high-resolution patches in [0, 1] with even dimensions divisible by 8.

    Returns:
        dict[str, torch.Tensor]: Single-channel lrx8 input and lrx4, lrx2 and hr luminance targets.

    Raises:
        ValueError: If the batch is not RGB or its spatial dimensions are not divisible by 8.
    """
    if hr.ndim != 4 or hr.size(1) != 3:
        raise ValueError("Expected RGB patches in NCHW layout")
    height, width = hr.shape[-2:]
    if height % 8 or width % 8:
        raise ValueError("Training patches must have dimensions divisible by 8")
    lr2 = bicubic_downsample(hr, height // 2, width // 2)
    lr4 = bicubic_downsample(hr, height // 4, width // 4)
    lr8 = bicubic_downsample(hr, height // 8, width // 8)
    return {"lrx8": rgb_to_y(lr8), "lrx4": rgb_to_y(lr4), "lrx2": rgb_to_y(lr2), "hr": rgb_to_y(hr)}


def merge_luma(lr_rgb: torch.Tensor, sr_y: torch.Tensor, scale: int) -> torch.Tensor:
    """Merge reconstructed luminance with bicubic-upsampled low-resolution chroma.

    Chroma is always taken from the low-resolution prediction input, never from a
    ground-truth reference. The function accepts CHW or NCHW tensors.

    Args:
        lr_rgb (torch.Tensor): Low-resolution RGB image in [0, 1] of shape (3, H, W) or (N, 3, H, W).
        sr_y (torch.Tensor): Reconstructed luminance in [0, 1] of shape (1, scale * H, scale * W) or (N, 1, scale * H, scale * W).
        scale (int): Supported magnification factor.

    Returns:
        torch.Tensor: Normalized RGB reconstruction clipped to [0, 1] with the input leading dimensions.

    Raises:
        ValueError: If shapes are incompatible or the scale is unsupported.
    """
    validate_scale(scale)
    single = lr_rgb.ndim == 3
    lr = lr_rgb.unsqueeze(0) if single else lr_rgb
    y = sr_y.unsqueeze(0) if sr_y.ndim == 3 else sr_y
    if lr.ndim != 4 or lr.size(1) != 3 or y.ndim != 4 or y.size(1) != 1 or y.size(0) != lr.size(0):
        raise ValueError("Expected matching RGB images and single-channel luminance")
    target = (lr.size(-2) * scale, lr.size(-1) * scale)
    if tuple(y.shape[-2:]) != target:
        raise ValueError("Reconstructed luminance size does not match the input scale")
    ycbcr = rgb_to_ycbcr(lr)
    chroma = F.interpolate(ycbcr[:, 1:], size=target, mode="bicubic", align_corners=False)
    result = ycbcr_to_rgb(torch.cat((y, chroma), dim=1)).clamp_(0, 1)
    return result.squeeze(0) if single else result


def random_crop(image: np.ndarray, size: int, *, rng: random.Random) -> np.ndarray:
    """Extract a random square training patch with replicated border padding.

    Args:
        image (np.ndarray): Decoded uint8 BGR image in HWC layout.
        size (int): Training patch side in pixels.
        rng (random.Random): Sample-specific random stream for training.

    Returns:
        np.ndarray: Square BGR crop with replicated edge padding as needed.
    """
    height, width = image.shape[:2]
    if min(height, width) < size:
        image = cv2.copyMakeBorder(image, 0, max(0, size - height), left=0, right=max(0, size - width), borderType=cv2.BORDER_REPLICATE)
    top = rng.randint(0, image.shape[0] - size)
    left = rng.randint(0, image.shape[1] - size)
    return image[top : top + size, left : left + size]


def replace_luma(image: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Replace luminance while keeping chroma from a normalized RGB image.

    Args:
        image (torch.Tensor): Normalized RGB images of shape (N, 3, H, W).
        y (torch.Tensor): Replacement luminance of shape (N, 1, H, W) in [0, 1].

    Returns:
        torch.Tensor: Normalized RGB reconstruction clipped to [0, 1].

    Raises:
        ValueError: If the shapes are incompatible.
    """
    if image.ndim != 4 or image.size(1) != 3 or y.shape != image[:, :1].shape:
        raise ValueError("Expected matching RGB images and single-channel luminance")
    ycbcr = rgb_to_ycbcr(image)
    return ycbcr_to_rgb(torch.cat((y, ycbcr[:, 1:]), dim=1)).clamp_(0, 1)


def rgb_to_y(image: torch.Tensor) -> torch.Tensor:
    """Convert normalized RGB images to BT.601 limited-range luminance.

    Args:
        image (torch.Tensor): RGB images of shape (N, 3, H, W) in [0, 1].

    Returns:
        torch.Tensor: Luminance images of shape (N, 1, H, W) in [16, 235] / 255.

    Raises:
        ValueError: If the input is not an NCHW RGB batch.
    """
    if image.ndim != 4 or image.size(1) != 3:
        raise ValueError("Expected RGB images in NCHW layout")
    weights = image.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    return (image * weights).sum(1, keepdim=True).add_(16.0).div_(255.0)


def rgb_to_ycbcr(image: torch.Tensor) -> torch.Tensor:
    """Convert normalized RGB images to BT.601 limited-range YCbCr.

    Args:
        image (torch.Tensor): RGB images of shape (N, 3, H, W) in [0, 1].

    Returns:
        torch.Tensor: YCbCr images with channels in limited-range 8-bit units divided by 255.

    Raises:
        ValueError: If the input is not an NCHW RGB batch.
    """
    if image.ndim != 4 or image.size(1) != 3:
        raise ValueError("Expected RGB images in NCHW layout")
    red, green, blue = image.unbind(1)
    y = (65.481 * red + 128.553 * green + 24.966 * blue + 16.0) / 255.0
    cb = (-37.797 * red - 74.203 * green + 112.0 * blue + 128.0) / 255.0
    cr = (112.0 * red - 93.786 * green - 18.214 * blue + 128.0) / 255.0
    return torch.stack((y, cb, cr), dim=1)


def save_image(path: Path, image: np.ndarray) -> None:
    """Write one BGR image and surface encoder failures.

    Args:
        path (Path): Destination path for the completed file.
        image (np.ndarray): HWC BGR image to encode.

    Raises:
        OSError: If the encoder cannot write the image.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def tensor_to_bgr(image: torch.Tensor) -> np.ndarray:
    """Convert one normalized CHW RGB prediction to a uint8 BGR array.

    Args:
        image (torch.Tensor): A single RGB image of shape (3, H, W) in [0, 1].

    Returns:
        np.ndarray: HWC BGR image rounded and clipped to the 8-bit range.
    """
    rgb = image.detach().permute(1, 2, 0).float().mul(255).round().clamp(0, 255).byte().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def ycbcr_to_rgb(image: torch.Tensor) -> torch.Tensor:
    """Convert BT.601 YCbCr images to normalized RGB without clipping.

    Args:
        image (torch.Tensor): YCbCr images of shape (N, 3, H, W) in limited-range units divided by 255.

    Returns:
        torch.Tensor: RGB images in [0, 1] before clamping.

    Raises:
        ValueError: If the input is not an NCHW three-channel batch.
    """
    if image.ndim != 4 or image.size(1) != 3:
        raise ValueError("Expected YCbCr images in NCHW layout")
    y, cb, cr = image.unbind(1)
    luminance = y * 255.0 - 16.0
    blue_difference = cb * 255.0 - 128.0
    red_difference = cr * 255.0 - 128.0
    red = (1.164383 * luminance + 1.596027 * red_difference) / 255.0
    green = (1.164383 * luminance - 0.391762 * blue_difference - 0.812968 * red_difference) / 255.0
    blue = (1.164383 * luminance + 2.017232 * blue_difference) / 255.0
    return torch.stack((red, green, blue), dim=1)
