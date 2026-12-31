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
import pytest
import torch

from lapsrn.models.networks import CharbonnierLoss, LapSRN


@pytest.mark.parametrize("shape, expected", [((8, 10), ((16, 20), (32, 40), (64, 80))), ((1, 1), ((2, 2), (4, 4), (8, 8)))])
def test_model_levels_and_gradients(shape: tuple[int, int], expected: tuple[tuple[int, int], ...]) -> None:
    """Produce the three pyramid scales with finite gradients.

    Args:
        shape (tuple[int, int]): Input height and width.
        expected (tuple[tuple[int, int], ...]): Expected spatial shapes for x2, x4 and x8.
    """
    torch.manual_seed(1729)
    model = LapSRN(channels=8, num_layers=2)
    x = torch.rand(2, 1, *shape, requires_grad=True)
    outputs = model(x)
    assert len(outputs) == 3
    for output, (height, width) in zip(outputs, expected, strict=True):
        assert output.shape == (2, 1, height, width)
        assert output.isfinite().all()
    sum(output.mean() for output in outputs).backward()
    assert x.grad.isfinite().all()
    assert all(parameter.grad.isfinite().all() for parameter in model.parameters())


def test_model_state_dict_keys_and_count() -> None:
    """Expose pyramid namespaces for the default and legacy depths."""
    model = LapSRN()
    keys = model.state_dict()
    assert model.architecture == {"channels": 64, "num_layers": 5}
    for name in (
        "conv1.0.weight",
        "conv1.0.bias",
        "laplacian_pyramid_conv1.0.cl.0.weight",
        "laplacian_pyramid_conv1.4.cl.0.bias",
        "laplacian_pyramid_conv1.5.weight",
        "laplacian_pyramid_conv1.5.bias",
        "laplacian_pyramid_conv2.weight",
        "laplacian_pyramid_conv3.bias",
        "laplacian_pyramid_conv4.0.cl.0.weight",
        "laplacian_pyramid_conv7.5.weight",
        "laplacian_pyramid_conv8.weight",
        "laplacian_pyramid_conv9.bias",
    ):
        assert name in keys
    assert keys["conv1.0.weight"].shape == (64, 1, 3, 3)
    assert keys["laplacian_pyramid_conv1.5.weight"].shape == (64, 64, 4, 4)
    assert keys["laplacian_pyramid_conv2.weight"].shape == (1, 1, 4, 4)
    assert len(keys) == 50
    legacy = LapSRN(num_layers=10).state_dict()
    assert "laplacian_pyramid_conv1.9.cl.0.bias" in legacy
    assert len(legacy) == 80
    assert len(LapSRN(channels=8, num_layers=2).state_dict()) == 20 + 6 * 2


@pytest.mark.parametrize("scale,level", [(2, 0), (4, 1), (8, 2)])
def test_forward_at_matches_full_pyramid(scale: int, level: int) -> None:
    """Compute only the requested level without changing its prediction.

    Args:
        scale (int): Requested magnification factor.
        level (int): Index of the corresponding output in the full pyramid tuple.
    """
    torch.manual_seed(23)
    model = LapSRN(channels=8, num_layers=2).eval()
    x = torch.rand(2, 1, 9, 11)
    with torch.inference_mode():
        expected = model(x)[level]
        actual = model.forward_at(x, scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_forward_at_skips_unused_pyramid_levels() -> None:
    """Stop before building levels beyond the requested scale."""
    model = LapSRN(channels=8, num_layers=2).eval()
    called = []
    for name in ("laplacian_pyramid_conv4", "laplacian_pyramid_conv7"):
        getattr(model, name).register_forward_hook(lambda module, args, output, name=name: called.append(name))
    x = torch.rand(1, 1, 9, 11)
    with torch.inference_mode():
        model.forward_at(x, 2)
    assert called == []
    with torch.inference_mode():
        model.forward_at(x, 4)
    assert called == ["laplacian_pyramid_conv4"]


@pytest.mark.parametrize("scale", [0, 1, 3, 16, True])
def test_forward_at_rejects_invalid_scale(scale: int) -> None:
    """Reject scales outside the trained pyramid.

    Args:
        scale (int): Unsupported magnification factor.
    """
    with pytest.raises(ValueError, match="Scale"):
        LapSRN(channels=8, num_layers=2).forward_at(torch.rand(1, 1, 4, 4), scale)


def test_model_initializes_bilinear_transposed_filters() -> None:
    """Start upsampling kernels from the repeated bilinear filter."""
    model = LapSRN(channels=8, num_layers=2)
    kernel = torch.tensor(
        [[0.0625, 0.1875, 0.1875, 0.0625], [0.1875, 0.5625, 0.5625, 0.1875], [0.1875, 0.5625, 0.5625, 0.1875], [0.0625, 0.1875, 0.1875, 0.0625]]
    )
    torch.testing.assert_close(model.laplacian_pyramid_conv2.weight[0, 0], kernel, rtol=0, atol=0)
    assert torch.count_nonzero(model.laplacian_pyramid_conv1[0].cl[0].bias) == 0


@pytest.mark.parametrize("x", [torch.rand(1, 3, 8, 8), torch.rand(8, 8), torch.rand(1, 1, 0, 4)])
def test_model_rejects_invalid_inputs(x: torch.Tensor) -> None:
    """Require a nonempty single-channel NCHW batch.

    Args:
        x (torch.Tensor): Invalid model input.
    """
    with pytest.raises(ValueError, match="NCHW"):
        LapSRN(channels=8, num_layers=2)(x)


def test_charbonnier_loss_matches_formula() -> None:
    """Compute the mean square-root penalty with its stability constant."""
    criterion = CharbonnierLoss(eps=1e-6)
    inputs = torch.zeros(2, 1, 3, 3)
    torch.testing.assert_close(criterion(inputs, inputs), torch.tensor(1e-3))
    target = torch.ones_like(inputs)
    expected = torch.sqrt(torch.tensor(1.0 + 1e-6))
    torch.testing.assert_close(criterion(inputs, target), expected)
    with pytest.raises(ValueError, match="positive"):
        CharbonnierLoss(0)
