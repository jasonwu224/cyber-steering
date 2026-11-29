import pytest
import torch

from cyber_steering.interventions.dim import (
    difference_in_means,
    project_out,
    subtract_direction,
)


def test_dim_is_normalized_and_projection_removes_component() -> None:
    positive = torch.tensor([[3.0, 0.0], [1.0, 0.0]])
    negative = torch.tensor([[-1.0, 0.0], [-1.0, 0.0]])
    direction = difference_in_means(positive, negative)
    projected = project_out(torch.tensor([[2.0, 5.0]]), direction)
    assert torch.allclose(torch.linalg.vector_norm(direction), torch.tensor(1.0))
    assert torch.allclose(projected, torch.tensor([[0.0, 5.0]]))


def test_bfloat16_preserves_dtype_and_rejects_zero_vectors() -> None:
    positive = torch.tensor([[3.0, 0.0], [1.0, 0.0]], dtype=torch.bfloat16)
    negative = torch.tensor([[-1.0, 0.0], [-1.0, 0.0]], dtype=torch.bfloat16)
    direction = difference_in_means(positive, negative)
    assert direction.dtype == torch.bfloat16

    activations = torch.tensor([[2.0, 5.0]], dtype=torch.bfloat16)
    projected = project_out(activations, direction)
    assert projected.dtype == torch.bfloat16
    assert torch.allclose(projected.float(), torch.tensor([[0.0, 5.0]]), atol=1e-2)

    with pytest.raises(ValueError, match="zero"):
        difference_in_means(positive, positive)

    with pytest.raises(ValueError, match="zero"):
        project_out(activations, torch.zeros(2))


def test_subtract_direction_preserves_polarity() -> None:
    act = torch.tensor([[2.0, 3.0]])
    pos_dir = torch.tensor([5.0, 0.0])
    neg_dir = torch.tensor([-5.0, 0.0])
    pos_out = subtract_direction(act, pos_dir, strength=1.5)
    neg_out = subtract_direction(act, neg_dir, strength=1.5)
    assert torch.allclose(pos_out, torch.tensor([[0.5, 3.0]]))
    assert torch.allclose(neg_out, torch.tensor([[3.5, 3.0]]))
