import torch

from agriflood.models.prithvi import tile_forward


def test_tile_forward_matches_a_pointwise_function_on_any_size() -> None:
    x = torch.rand(1, 6, 300, 410)
    out = tile_forward(lambda t: t.mean(dim=1, keepdim=True), x, tile=224, stride=160)
    assert out.shape == (1, 1, 300, 410)
    assert torch.allclose(out, x.mean(dim=1, keepdim=True), atol=1e-6)


def test_small_inputs_are_padded_and_cropped_back() -> None:
    x = torch.rand(2, 6, 100, 120)
    out = tile_forward(lambda t: t.mean(dim=1, keepdim=True), x)
    assert out.shape == (2, 1, 100, 120)
