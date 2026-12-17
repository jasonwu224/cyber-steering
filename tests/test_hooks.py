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


def test_ablate_direction_hooks_supports_single_mixer_nemotron_blocks():
    class _FakeMixerBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mixer = _FakeAttn()

        def forward(self, hidden_states):
            return self.mixer(hidden_states)

    class _FakeNemotronH(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Module()
            self.backbone.layers = torch.nn.ModuleList([_FakeMixerBlock(), _FakeMixerBlock()])

    model = _FakeNemotronH()
    handles = hooks.ablate_direction_hooks(model, torch.tensor([1.0, 0.0]))
    try:
        assert len(handles) == 4  # 2 layers * (1 pre + 1 mixer post)
        out = model.backbone.layers[0](torch.tensor([[3.0, 5.0]]))
        assert torch.allclose(out, torch.tensor([[0.0, 5.0]]), atol=1e-6)
    finally:
        hooks.remove_hooks(handles)


def test_moe_3d_expert_weight_ortho_and_expert_subblock_hooks():
    from cyber_steering.interventions.base import SubspaceBasis
    from cyber_steering.interventions.weight_ortho import apply_weight_orthogonalization

    class _FakeExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = torch.nn.Parameter(torch.ones(4, 3, 2))

        def forward(self, hidden_states):
            return hidden_states

    class _FakeMoEBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _FakeAttn()
            self.mlp = _FakeMLP()
            self.experts = _FakeExperts()

        def forward(self, hidden_states):
            return self.self_attn(hidden_states)[0] + self.mlp(hidden_states) + self.experts(hidden_states)

    class _FakeMoEModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList([_FakeMoEBlock()])

    model = _FakeMoEModel()
    handles = hooks.ablate_direction_hooks(model, torch.tensor([1.0, 0.0, 0.0]))
    try:
        assert len(handles) == 4  # 1 pre + self_attn + mlp + experts
        out = model.model.language_model.layers[0](torch.tensor([[3.0, 2.0, 1.0]]))
        assert torch.allclose(out, torch.tensor([[0.0, 6.0, 3.0]]), atol=1e-6)
    finally:
        hooks.remove_hooks(handles)

    basis = SubspaceBasis(
        basis_by_layer={0: torch.tensor([[1.0, 0.0, 0.0]])},
        selected_layers=[0],
        method="dim",
    )
    modified = apply_weight_orthogonalization(model, basis, target_modules=("down_proj",))
    assert "model.language_model.layers.0.experts.down_proj" in modified
    proj_along_dir = model.model.language_model.layers[0].experts.down_proj[:, 0, :]
    assert torch.allclose(proj_along_dir, torch.zeros_like(proj_along_dir), atol=1e-6)


def test_hyper_connection_multistream_hooks_and_activation_collapse():
    class _FakeHCLayer(torch.nn.Module):
        def __init__(self, d_model=3, hc_count=4):
            super().__init__()
            self.d_model = d_model
            self.hc_count = hc_count
            self.self_attn = _FakeAttn()
            self.mlp = _FakeMLP()

        def forward(self, hidden_states):
            # hidden_states: [B, T, hc_count * d_model]
            mixed = hidden_states.reshape(*hidden_states.shape[:-1], self.hc_count, self.d_model).mean(dim=-2)
            a = self.self_attn(mixed)
            m = self.mlp(a)
            return hidden_states + m.repeat(1, 1, self.hc_count)

    class _FakeHCModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": 3})()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([_FakeHCLayer(3, 4)])

    model = _FakeHCModel()
    r = torch.tensor([1.0, 0.0, 0.0], requires_grad=True)
    # 4 streams of [3, 2, 1] concatenated along last dim -> width 12
    x = torch.tensor([[[3.0, 2.0, 1.0]]]).repeat(1, 1, 4)

    handles = hooks.ablate_direction_hooks(model, r)
    try:
        out = model.model.layers[0](x)
        streams = out.reshape(1, 1, 4, 3)
        # First component ablated across every stream; other components preserved and doubled by residual add
        assert torch.allclose(streams[..., 0], torch.zeros(1, 1, 4), atol=1e-6)
        assert torch.allclose(streams[..., 1], torch.full((1, 1, 4), 4.0), atol=1e-6)
        assert torch.allclose(streams[..., 2], torch.full((1, 1, 4), 2.0), atol=1e-6)
        out.sum().backward()
        assert r.grad is not None
    finally:
        hooks.remove_hooks(handles)

    vec = torch.tensor([10.0, 0.0, 0.0])
    handle = hooks.add_direction_hook(model, 0, vec)
    try:
        out_add = model.model.layers[0](x)
        streams_add = out_add.reshape(1, 1, 4, 3)
        # Each stream receives +10 -> 13, then residual add doubles it -> 26
        assert torch.allclose(streams_add[..., 0], torch.full((1, 1, 4), 26.0), atol=1e-6)
    finally:
        handle.remove()


def test_wrapped_gated_output_projection_weight_ortho():
    from cyber_steering.interventions.base import SubspaceBasis
    from cyber_steering.interventions.weight_ortho import apply_weight_orthogonalization

    class _FakeGatedOProj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(3, 2, bias=False)
            self.linear = torch.nn.Linear(2, 3, bias=False)
            torch.nn.init.ones_(self.linear.weight)

    class _FakeInklingLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.o_proj = _FakeGatedOProj()
            self.mlp = _FakeMLP()

    class _FakeInklingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.llm = torch.nn.Module()
            self.model.llm.layers = torch.nn.ModuleList([_FakeInklingLayer()])

    model = _FakeInklingModel()
    basis = SubspaceBasis(
        basis_by_layer={0: torch.tensor([[1.0, 0.0, 0.0]])},
        selected_layers=[0],
        method="dim",
    )
    modified = apply_weight_orthogonalization(model, basis, target_modules=("o_proj",))
    assert modified == ["model.llm.layers.0.self_attn.o_proj.linear"]
    w = model.model.llm.layers[0].self_attn.o_proj.linear.weight
    assert torch.allclose(w[0], torch.zeros_like(w[0]), atol=1e-6)
