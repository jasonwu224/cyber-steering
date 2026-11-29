from pathlib import Path

import pytest
import torch
from torch import nn

from cyber_steering.diagnostics import (
    linear_delta_top_directions,
    subspace_overlap,
)
from cyber_steering.interventions import (
    DIMEstimator,
    SubspaceBasis,
    apply_weight_orthogonalization,
    get_estimator,
    orthonormalize_basis,
    project_out,
)


def test_orthonormalize_preserves_1d_sign_and_orthonormalizes_cone() -> None:
    pos = orthonormalize_basis(torch.tensor([3.0, 0.0]))
    neg = orthonormalize_basis(torch.tensor([-3.0, 0.0]))
    assert torch.allclose(pos, torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(neg, torch.tensor([[-1.0, 0.0]]))

    raw = torch.tensor([[2.0, 0.0, 0.0, 0.0], [1.0, 3.0, 0.0, 0.0]])
    basis = orthonormalize_basis(raw)
    assert basis.shape == (2, 4)
    assert torch.allclose(basis @ basis.T, torch.eye(2), atol=1e-6)


def test_multidirection_projection_cone_sampling_and_persistence(tmp_path: Path) -> None:
    basis_2x4 = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    )
    x = torch.tensor([[[4.0, -3.0, 2.5, -1.5]]])
    projected = project_out(x, basis_2x4)
    assert torch.allclose(projected, torch.tensor([[[0.0, 0.0, 2.5, -1.5]]]), atol=1e-6)

    subspace = SubspaceBasis(
        basis_by_layer={0: basis_2x4},
        selected_layers=[0],
        method="rco",
        metadata={"cone_rank": 2},
    )
    gen = torch.Generator().manual_seed(42)
    ray = subspace.sample_cone_ray(0, generator=gen)
    assert ray.shape == (4,)
    assert torch.allclose(torch.linalg.vector_norm(ray), torch.tensor(1.0), atol=1e-6)
    assert ray[0] > 0 and ray[1] > 0
    assert torch.allclose(ray[2:], torch.zeros(2), atol=1e-6)

    saved = subspace.save(tmp_path / "rco_basis.pt")
    loaded = SubspaceBasis.load(saved)
    assert loaded.method == "rco"
    assert loaded.selected_layers == [0]
    assert loaded.metadata == {"cone_rank": 2}
    assert torch.allclose(loaded.get_basis(0), subspace.get_basis(0))


def test_dim_estimator_registry_and_weight_orthogonalization() -> None:
    estimator_cls = get_estimator("dim")
    assert estimator_cls is DIMEstimator

    subspace = estimator_cls().estimate(
        positive_by_layer={0: torch.tensor([[2.0, 0.0, 0.0, 0.0]])},
        negative_by_layer={0: torch.tensor([[0.0, 0.0, 0.0, 0.0]])},
        selected_layers=[0],
    )

    class ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(4, 4, bias=True)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(4, 4, bias=False)

    class ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([ToyBlock(), ToyBlock()])

    torch.manual_seed(0)
    model = ToyModel()
    layer1_before = model.layers[1].self_attn.o_proj.weight.detach().clone()

    modified = apply_weight_orthogonalization(
        model,
        subspace,
        target_modules=("o_proj", "down_proj"),
    )
    assert modified == ["layers.0.mlp.down_proj", "layers.0.self_attn.o_proj"]

    basis0 = subspace.get_basis(0)
    assert torch.allclose(
        basis0 @ model.layers[0].self_attn.o_proj.weight.float(),
        torch.zeros((1, 4)),
        atol=1e-6,
    )
    assert torch.allclose(
        basis0 @ model.layers[0].mlp.down_proj.weight.float(),
        torch.zeros((1, 4)),
        atol=1e-6,
    )
    assert torch.allclose(model.layers[1].self_attn.o_proj.weight, layer1_before)

    # Guard against unmerged LoRA adapters (bc_then_ab safety invariant)
    model.layers[0].self_attn.o_proj.lora_A = nn.ModuleDict(
        {"default": nn.Linear(4, 2, bias=False)}
    )
    with pytest.raises(RuntimeError, match="Unmerged LoRA"):
        apply_weight_orthogonalization(model, subspace)


def test_subspace_overlap_and_linear_delta_directions() -> None:
    b_ab = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    b_orth = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    same = subspace_overlap(b_ab, b_ab)
    orth = subspace_overlap(b_ab, b_orth)
    assert same["max_cosine"] == pytest.approx(1.0, abs=1e-5)
    assert same["min_angle_deg"] == pytest.approx(0.0, abs=1e-3)
    assert orth["max_cosine"] == pytest.approx(0.0, abs=1e-5)
    assert orth["min_angle_deg"] == pytest.approx(90.0, abs=1e-3)

    # Rank-1 delta weight aligned with e0
    delta_w = torch.outer(torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([2.0, -1.0, 0.5, 0.25]))
    top_dir = linear_delta_top_directions(delta_w, rank=1)
    assert subspace_overlap(b_ab, top_dir)["max_cosine"] == pytest.approx(1.0, abs=1e-5)
