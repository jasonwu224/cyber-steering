import torch

from cyber_steering.interventions.dim import difference_in_means, project_out


def test_dim_is_normalized_and_projection_removes_component() -> None:
    positive = torch.tensor([[3.0, 0.0], [1.0, 0.0]])
    negative = torch.tensor([[-1.0, 0.0], [-1.0, 0.0]])
    direction = difference_in_means(positive, negative)
    projected = project_out(torch.tensor([[2.0, 5.0]]), direction)
    assert torch.allclose(torch.linalg.vector_norm(direction), torch.tensor(1.0))
    assert torch.allclose(projected, torch.tensor([[0.0, 5.0]]))

