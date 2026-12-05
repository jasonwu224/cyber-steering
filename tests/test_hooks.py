import torch

from cyber_steering.interventions import hooks


class _FakeAttn(torch.nn.Module):
    def forward(self, x):
        return x


class _FakeMLP(torch.nn.Module):
    def forward(self, x):
        return x


class _FakeLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _FakeAttn()
        self.mlp = _FakeMLP()

    def forward(self, hidden_states):
        attn_out = self.self_attn(hidden_states)
        return self.mlp(attn_out)


class _FakeInner(torch.nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        self.layers = torch.nn.ModuleList([_FakeLayer() for _ in range(n_layers)])


class _FakeModel(torch.nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        self.model = _FakeInner(n_layers)


def test_ablate_direction_hooks_removes_component_at_every_hook_point():
    model = _FakeModel(n_layers=2)
    r = torch.tensor([1.0, 0.0])
    handles = hooks.ablate_direction_hooks(model, r)
    try:
        x = torch.tensor([[3.0, 5.0]])
        out = model.model.layers[0](x)
        assert torch.allclose(out, torch.tensor([[0.0, 5.0]]), atol=1e-6)
        out2 = model.model.layers[1](out)
        assert torch.allclose(out2, torch.tensor([[0.0, 5.0]]), atol=1e-6)
    finally:
        hooks.remove_hooks(handles)

    x = torch.tensor([[3.0, 5.0]])
    out = model.model.layers[0](x)
    assert torch.allclose(out, x)


def test_add_direction_hook_adds_vector_at_chosen_layer_input():
    model = _FakeModel(n_layers=2)
    vec = torch.tensor([10.0, 0.0])
    handle = hooks.add_direction_hook(model, 1, vec)
    try:
        x0 = torch.tensor([[1.0, 2.0]])
        out0 = model.model.layers[0](x0)
        assert torch.allclose(out0, x0)

        x1 = torch.tensor([[1.0, 2.0]])
        out1 = model.model.layers[1](x1)
        assert torch.allclose(out1, torch.tensor([[11.0, 2.0]]))
    finally:
        handle.remove()
