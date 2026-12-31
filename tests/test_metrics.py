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

import pytest
import torch

from lapsrn.metrics.quality import compute_psnr_ssim


@pytest.mark.parametrize("y_only", [True, False])
def test_metrics_crop_and_color(y_only: bool) -> None:
    """Check border exclusion and the BT.601 coefficients on RGB inputs.

    Args:
        y_only (bool): Whether to measure the luminance channel only.
    """
    gt = torch.zeros(2, 3, 15, 17)
    sr = gt.clone()
    sr[0, :, :2] = 1
    sr[1, 0] = 1
    psnr, ssim = compute_psnr_ssim(sr, gt, 2, y_only=y_only)
    mse = (65.481 / 255) ** 2 if y_only else 1 / 3
    assert psnr.tolist() == pytest.approx([10 * math.log10(1 / 1e-8), 10 * math.log10(1 / (mse + 1e-8))])
    assert ssim[0] == 1 and ssim[1] < 1


def test_metrics_grayscale() -> None:
    """Score single-channel luminance without color conversion."""
    gt = torch.zeros(1, 1, 24, 24)
    sr = torch.ones_like(gt)
    psnr, ssim = compute_psnr_ssim(sr, gt, 2, y_only=True)
    expected = 10 * math.log10(1 / (1 + 1e-8))
    assert psnr.item() == pytest.approx(expected, abs=1e-5)
    assert ssim.item() < 1


def test_metrics_validate_window() -> None:
    """Reject images smaller than the SSIM window after shaving."""
    image = torch.zeros(1, 3, 14, 15)
    with pytest.raises(ValueError, match="SSIM"):
        compute_psnr_ssim(image, image, 2)
    with pytest.raises(ValueError, match="grayscale or RGB"):
        compute_psnr_ssim(torch.zeros(1, 2, 20, 20), torch.zeros(1, 2, 20, 20))
    with pytest.raises(ValueError, match="SSIM"):
        compute_psnr_ssim(image, image, -1)


def test_metrics_paper_quantization() -> None:
    """Round predictions to 8-bit levels for the paper protocol."""
    gt = torch.zeros(1, 1, 24, 24)
    sr = torch.full_like(gt, 10.6 / 255)
    expected = 10 * math.log10(1 / ((11 / 255) ** 2 + 1e-8))
    value = compute_psnr_ssim(sr, gt, 2, y_only=True, paper=True)[0].item()
    assert value == pytest.approx(expected, abs=1e-4)
