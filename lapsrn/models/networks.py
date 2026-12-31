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
from collections.abc import Iterator

import numpy as np
import torch
from torch import nn

from lapsrn.config import SCALE_TO_LEVEL, validate_scale


class ConvLayer(nn.Module):
    """Apply a 3 x 3 convolution and leaky ReLU inside one pyramid level."""

    def __init__(self, channels: int) -> None:
        """Build the convolution block.

        Args:
            channels (int): Number of feature channels.
        """
        super().__init__()
        self.cl = nn.Sequential(nn.Conv2d(channels, channels, (3, 3), stride=(1, 1), padding=(1, 1)), nn.LeakyReLU(0.2, True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features for the next pyramid layer.

        Args:
            x (torch.Tensor): NCHW features with channels channels.

        Returns:
            torch.Tensor: Activated features of the same shape.
        """
        return self.cl(x)


class LapSRN(nn.Module):
    """Reconstruct x2, x4 and x8 luminance residuals with a Laplacian pyramid.

    The module names and parameter keys match the legacy flat LapSRN implementation so
    existing state dictionaries load strictly without renaming. The forward pass returns
    the three unclipped pyramid outputs; clamp outside the network for display and metrics.

    Attributes:
        architecture (dict[str, int]): Channel width and layers per level saved with exported weights.
    """

    def __init__(self, channels: int = 64, num_layers: int = 5) -> None:
        """Register the shared feature extractor and three progressive pyramid levels.

        Args:
            channels (int): Feature width of the pyramid convolutions. Defaults to 64.
            num_layers (int): Convolution layers per pyramid level before upsampling. Defaults to 5.

        Raises:
            ValueError: If channels or num_layers is not a positive integer.
        """
        super().__init__()
        for name, value in dict(channels=channels, num_layers=num_layers).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.architecture = dict(channels=channels, num_layers=num_layers)
        self.conv1 = nn.Sequential(nn.Conv2d(1, channels, (3, 3), stride=(1, 1), padding=(1, 1)), nn.LeakyReLU(0.2, True))

        # Scale 2
        self.laplacian_pyramid_conv1 = self._build_pyramid_block(channels, num_layers)
        self.laplacian_pyramid_conv2 = nn.ConvTranspose2d(1, 1, (4, 4), stride=(2, 2), padding=(1, 1))
        self.laplacian_pyramid_conv3 = nn.Conv2d(channels, 1, (3, 3), stride=(1, 1), padding=(1, 1))

        # Scale 4
        self.laplacian_pyramid_conv4 = self._build_pyramid_block(channels, num_layers)
        self.laplacian_pyramid_conv5 = nn.ConvTranspose2d(1, 1, (4, 4), stride=(2, 2), padding=(1, 1))
        self.laplacian_pyramid_conv6 = nn.Conv2d(channels, 1, (3, 3), stride=(1, 1), padding=(1, 1))

        # Scale 8
        self.laplacian_pyramid_conv7 = self._build_pyramid_block(channels, num_layers)
        self.laplacian_pyramid_conv8 = nn.ConvTranspose2d(1, 1, (4, 4), stride=(2, 2), padding=(1, 1))
        self.laplacian_pyramid_conv9 = nn.Conv2d(channels, 1, (3, 3), stride=(1, 1), padding=(1, 1))
        self._initialize_weights()

    @staticmethod
    def _build_pyramid_block(channels: int, num_layers: int) -> nn.Sequential:
        """Build one pyramid level with its convolutions, upsampling and activation.

        Args:
            channels (int): Number of feature channels.
            num_layers (int): Number of ConvLayer blocks before upsampling.

        Returns:
            nn.Sequential: Feature convolutions followed by transposed convolution and activation.
        """
        layers: list[nn.Module] = [ConvLayer(channels) for _ in range(num_layers)]
        layers.extend([nn.ConvTranspose2d(channels, channels, (4, 4), stride=(2, 2), padding=(1, 1)), nn.LeakyReLU(0.2, True)])
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict luminance residuals at 2x, 4x and 8x from one low-resolution input.

        Args:
            x (torch.Tensor): NCHW single-channel input in the training luminance range.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Unclipped x2, x4 and x8 predictions.

        Raises:
            ValueError: If the input is not a nonempty NCHW batch with one channel.
        """
        self._validate_input(x)
        out1, out2, out3 = self._pyramid(x)
        return out1, out2, out3

    def forward_at(self, x: torch.Tensor, scale: int) -> torch.Tensor:
        """Reconstruct only the requested pyramid level.

        Args:
            x (torch.Tensor): NCHW single-channel luminance input.
            scale (int): Supported magnification factor of 2, 4 or 8.

        Returns:
            torch.Tensor: Unclipped prediction at the requested scale.

        Raises:
            ValueError: If the scale is unsupported or the input layout is invalid.
        """
        validate_scale(scale)
        self._validate_input(x)
        level = SCALE_TO_LEVEL[scale]
        for index, output in enumerate(self._pyramid(x)):
            if index == level:
                return output
        raise AssertionError("Pyramid did not produce the requested level")

    def _validate_input(self, x: torch.Tensor) -> None:
        """Require a nonempty single-channel NCHW batch.

        Args:
            x (torch.Tensor): Candidate luminance input.

        Raises:
            ValueError: If the input is not a nonempty single-channel NCHW batch.
        """
        if x.ndim != 4 or x.size(1) != 1 or min(x.shape[-2:]) < 1:
            raise ValueError("Expected an NCHW batch with one channel and positive spatial dimensions")

    def _pyramid(self, x: torch.Tensor) -> Iterator[torch.Tensor]:
        """Yield each progressively reconstructed pyramid level.

        Args:
            x (torch.Tensor): Validated single-channel NCHW luminance batch.

        Yields:
            torch.Tensor: Unclipped x2, x4 and x8 predictions in order.
        """
        out = self.conv1(x)

        lpc1 = self.laplacian_pyramid_conv1(out)
        lpc2 = self.laplacian_pyramid_conv2(x)
        lpc3 = self.laplacian_pyramid_conv3(lpc1)
        out1 = lpc2 + lpc3
        yield out1

        lpc4 = self.laplacian_pyramid_conv4(lpc1)
        lpc5 = self.laplacian_pyramid_conv5(out1)
        lpc6 = self.laplacian_pyramid_conv6(lpc4)
        out2 = lpc5 + lpc6
        yield out2

        lpc7 = self.laplacian_pyramid_conv7(lpc4)
        lpc8 = self.laplacian_pyramid_conv8(out2)
        lpc9 = self.laplacian_pyramid_conv9(lpc7)
        out3 = lpc8 + lpc9
        yield out3

    def _initialize_weights(self) -> None:
        """Initialize convolutions with Kaiming weights and transposed kernels with bilinear filters."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            if isinstance(module, nn.ConvTranspose2d):
                c1, c2, h, w = module.weight.data.size()
                weight = get_upsample_filter(h)
                module.weight.data = weight.view(1, 1, h, w).repeat(c1, c2, 1, 1)
                if module.bias is not None:
                    module.bias.data.zero_()


class CharbonnierLoss(nn.Module):
    """Compute the mean Charbonnier penalty sqrt(error^2 + epsilon)."""

    def __init__(self, eps: float = 1e-6) -> None:
        """Store the positive stability constant.

        Args:
            eps (float): Constant inside the square root. Defaults to 1e-6.

        Raises:
            ValueError: If eps is not finite and positive.
        """
        super().__init__()
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.eps = eps

    def forward(self, inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Score the mean elementwise difference.

        Args:
            inputs (torch.Tensor): Predicted tensor.
            target (torch.Tensor): Matching reference tensor.

        Returns:
            torch.Tensor: Scalar mean Charbonnier loss.
        """
        return torch.mean(torch.sqrt(torch.pow(target - inputs, 2) + self.eps))


def get_upsample_filter(size: int) -> torch.Tensor:
    """Build a 2D bilinear kernel suitable for transposed-convolution initialization.

    Args:
        size (int): Square kernel side length.

    Returns:
        torch.Tensor: Float32 bilinear kernel of shape (size, size).
    """
    factor = (size + 1) // 2
    center = factor - 1 if size % 2 == 1 else factor - 0.5
    og = np.ogrid[:size, :size]
    return torch.from_numpy((1 - abs(og[0] - center) / factor) * (1 - abs(og[1] - center) / factor)).float()
