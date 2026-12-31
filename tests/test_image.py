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
import random
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from lapsrn.utils.image import (
    benchmark_pair,
    bgr_to_tensor,
    bicubic_downsample,
    bicubic_upsample,
    luminance_pyramid,
    merge_luma,
    random_crop,
    rgb_to_y,
    rgb_to_ycbcr,
    save_image,
    tensor_to_bgr,
    ycbcr_to_rgb,
)


def test_bgr_file_and_array_round_trip(tmp_path: Path) -> None:
    """Keep RGB model inputs and OpenCV BGR outputs consistent.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
    """
    image = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(12, 8, 3)
    path = tmp_path / "nested" / "image.png"
    save_image(path, image)
    tensor = bgr_to_tensor(path)
    assert tensor.shape == (3, 12, 8)
    torch.testing.assert_close(tensor, bgr_to_tensor(image), rtol=0, atol=0)
    np.testing.assert_array_equal(tensor_to_bgr(tensor), cv2.imread(str(path)))


@pytest.mark.parametrize("image", [np.zeros((5, 7), np.uint8), np.zeros((5, 7, 3), np.float32)])
def test_reject_invalid_bgr_arrays(image: np.ndarray) -> None:
    """Reject grayscale and floating point inputs before inference.

    Args:
        image (np.ndarray): Array with an unsupported dtype or channel count.
    """
    with pytest.raises(ValueError, match="BGR"):
        bgr_to_tensor(image)


def test_random_crop_is_deterministic_and_pads_small_images() -> None:
    """Repeat the same crop for one sample stream and pad undersized images."""
    image = np.arange(9 * 11 * 3, dtype=np.uint8).reshape(9, 11, 3)
    first = random_crop(image, 6, rng=random.Random("seed"))
    second = random_crop(image, 6, rng=random.Random("seed"))
    np.testing.assert_array_equal(first, second)
    assert first.shape == (6, 6, 3)
    padded = random_crop(image, 20, rng=random.Random(1))
    assert padded.shape == (20, 20, 3)


def test_luminance_and_ycbcr_conversions() -> None:
    """Use BT.601 limited-range coefficients and preserve colors on round trips."""
    image = torch.full((1, 3, 2, 2), 0.2)
    y = rgb_to_y(image)
    expected = (0.2 * 65.481 + 0.2 * 128.553 + 0.2 * 24.966 + 16) / 255
    assert y.shape == (1, 1, 2, 2)
    torch.testing.assert_close(y.reshape(4), torch.full((4,), expected))
    rgb = torch.tensor([[[0.3, 0.5], [0.2, 0.7]], [[0.4, 0.6], [0.5, 0.3]], [[0.2, 0.4], [0.6, 0.5]]]).unsqueeze(0)
    restored = ycbcr_to_rgb(rgb_to_ycbcr(rgb)).clamp(0, 1)
    torch.testing.assert_close(restored, rgb, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_merge_luma_uses_upsampled_lr_chroma(scale: int) -> None:
    """Reconstruct RGB from SR luminance and only low-resolution chroma.

    Args:
        scale (int): Supported magnification factor.
    """
    lr = torch.zeros(1, 3, 4, 6)
    lr[:, 0] = 0.25
    lr[:, 2] = 0.75
    sr_y = torch.full((1, 1, 4 * scale, 6 * scale), 0.5)
    result = merge_luma(lr, sr_y, scale)
    assert result.shape == (1, 3, 4 * scale, 6 * scale)
    assert 0 <= result.min() <= result.max() <= 1
    chroma = torch.nn.functional.interpolate(rgb_to_ycbcr(lr)[:, 1:], size=(4 * scale, 6 * scale), mode="bicubic", align_corners=False)
    expected = ycbcr_to_rgb(torch.cat((sr_y, chroma), dim=1)).clamp(0, 1)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    # Chroma stays constant under interpolation for this flat input, matching the LR hue.
    assert (result[:, 2] - result[:, 0]).abs().max() > 0.1
    with pytest.raises(ValueError, match="does not match"):
        merge_luma(lr, torch.zeros(1, 1, 4 * scale, 6 * scale + 1), scale)
    with pytest.raises(ValueError, match="Scale"):
        merge_luma(lr, sr_y, 3)


def test_bicubic_downsample_and_benchmark_pair() -> None:
    """Antialias, quantize and crop aligned integer pairs."""
    image = torch.ones(2, 3, 51, 83)
    output = bicubic_downsample(image, 20, 31)
    assert output.shape == (2, 3, 20, 31) and output.eq(1).all()
    assert (output * 255).round().equal(output * 255)
    with pytest.raises(ValueError, match="downsampling"):
        bicubic_downsample(image, 0, 4)
    gt = torch.rand(3, 64, 80)
    lr, target = benchmark_pair(gt, 8)
    assert lr.shape == (3, 8, 10) and target.shape == (3, 64, 80)
    assert target.equal(gt)
    assert ((lr * 255).round() == lr * 255).all()
    with pytest.raises(ValueError, match="too small"):
        benchmark_pair(torch.zeros(3, 12, 12), 8)


def test_luminance_pyramid_shapes_and_range() -> None:
    """Build the 1/8 input and all three deep-supervision luminance targets."""
    hr = torch.rand(2, 3, 32, 32)
    levels = luminance_pyramid(hr)
    assert levels["lrx8"].shape == (2, 1, 4, 4)
    assert levels["lrx4"].shape == (2, 1, 8, 8)
    assert levels["lrx2"].shape == (2, 1, 16, 16)
    assert levels["hr"].shape == (2, 1, 32, 32)
    for tensor in levels.values():
        assert tensor.min() >= 16 / 255 - 1e-6 and tensor.max() <= 235 / 255 + 1e-6
        assert tensor.isfinite().all()
    with pytest.raises(ValueError, match="divisible by 8"):
        luminance_pyramid(torch.rand(1, 3, 30, 32))
    with pytest.raises(ValueError, match="NCHW"):
        luminance_pyramid(torch.rand(1, 1, 32, 32))


def test_bicubic_upsample_shapes() -> None:
    """Upsample CHW and NCHW tensors by each supported factor."""
    image = torch.rand(3, 5, 7)
    assert bicubic_upsample(image, 2).shape == (3, 10, 14)
    assert bicubic_upsample(image.unsqueeze(0), 4).shape == (1, 3, 20, 28)
    assert bicubic_upsample(image.unsqueeze(0), 8).shape == (1, 3, 40, 56)
    with pytest.raises(ValueError, match="Scale"):
        bicubic_upsample(image, 3)
