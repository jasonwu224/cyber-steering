from types import SimpleNamespace

import torch
from torch import nn

from cyber_steering.interventions import (
    RDOEstimator,
    apply_weight_orthogonalization,
    get_estimator,
    hooks,
    orthogonalize_embedding,
    selection,
)


class _BatchEncoding(dict):
    @property
    def input_ids(self) -> torch.Tensor:
        return self["input_ids"]

    def to(self, device: torch.device) -> "_BatchEncoding":
        return _BatchEncoding({k: v.to(device) for k, v in self.items()})


class _FakeTokenizer:
    """Minimal left-padded tokenizer supporting optional ``enable_thinking``."""

    def __init__(self, *, accepts_enable_thinking: bool = True) -> None:
        self.padding_side = "left"
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._accepts_enable_thinking = accepts_enable_thinking
        self.last_template_kwargs: dict | None = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        if not self._accepts_enable_thinking and "enable_thinking" in kwargs:
            raise TypeError("apply_chat_template() got an unexpected keyword 'enable_thinking'")
        self.last_template_kwargs = dict(kwargs)
        content = messages[0]["content"]
        prefix = "THINK:" if kwargs.get("enable_thinking") else "PLAIN:"
        return f"{prefix}{content}|END"

    def _encode_one(self, text: str) -> list[int]:
        if "harm" in text.lower():
            return [2, 3, 7]
        return [4, 5, 7]

    def __call__(
        self,
        texts,
        return_tensors="pt",
        padding=False,
        add_special_tokens=False,
    ) -> _BatchEncoding:
        if isinstance(texts, str):
            rows = [self._encode_one(texts)]
        else:
            rows = [self._encode_one(t) for t in texts]
        max_len = max(len(r) for r in rows)
        padded = [[self.pad_token_id] * (max_len - len(r)) + r for r in rows]
        ids = torch.tensor(padded, dtype=torch.long)
        mask = (ids != self.pad_token_id).long()
        return _BatchEncoding({"input_ids": ids, "attention_mask": mask})


class _FakeLinearAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mix token positions so last-token hidden state depends on earlier prompt tokens.
        return self.out_proj(x.cumsum(dim=1) / max(1, x.shape[1]))


class _FakeSelfAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(x.cumsum(dim=1) / max(1, x.shape[1]))


class _FakeMLP(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.down_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(x)


class _FakeQwen35Layer(nn.Module):
    def __init__(self, d_model: int, *, use_linear_attn: bool) -> None:
        super().__init__()
        if use_linear_attn:
            self.linear_attn = _FakeLinearAttn(d_model)
        else:
            self.self_attn = _FakeSelfAttn(d_model)
        self.mlp = _FakeMLP(d_model)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        mixer = getattr(self, "linear_attn", None) or self.self_attn
        h = hidden_states + mixer(hidden_states)
        return h + self.mlp(h)


class _FakeVisionBlock(nn.Module):
    """Different hidden size to verify vision encoder is never touched."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.out_proj = nn.Linear(8, 8, bias=False)


class _FakeQwen35ForConditionalGeneration(nn.Module):
    """Mirrors Qwen 3.5 4B/9B: model.language_model.layers (3:1 hybrid) + visual + text_config."""

    def __init__(self, vocab_size: int = 12, d_model: int = 4) -> None:
        super().__init__()
        lm = nn.Module()
        lm.embed_tokens = nn.Embedding(vocab_size, d_model)
        lm.layers = nn.ModuleList(
            [
                _FakeQwen35Layer(d_model, use_linear_attn=True),
                _FakeQwen35Layer(d_model, use_linear_attn=True),
                _FakeQwen35Layer(d_model, use_linear_attn=True),
                _FakeQwen35Layer(d_model, use_linear_attn=False),
            ]
        )
        lm.norm = nn.LayerNorm(d_model)

        visual = nn.Module()
        visual.blocks = nn.ModuleList([_FakeVisionBlock()])

        inner = nn.Module()
        inner.language_model = lm
        inner.visual = visual
        self.model = inner

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = lm.embed_tokens.weight  # tied embeddings
        self.config = SimpleNamespace(
            tie_word_embeddings=True,
            text_config=SimpleNamespace(hidden_size=d_model, tie_word_embeddings=True),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
        del attention_mask, use_cache
        lm = self.model.language_model
        h = lm.embed_tokens(input_ids)
        for layer in lm.layers:
            h = layer(h)
        h = lm.norm(h)
        return SimpleNamespace(logits=self.lm_head(h))

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **_kwargs) -> torch.Tensor:
        seq = input_ids
        for _ in range(max_new_tokens):
            next_tok = self.forward(seq).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, next_tok], dim=1)
        return seq


def test_format_prompt_supports_qwen_and_non_qwen_tokenizers() -> None:
    qwen_tok = _FakeTokenizer(accepts_enable_thinking=True)
    assert selection.format_prompt(qwen_tok, "hi").startswith("PLAIN:")
    assert selection.format_prompt(
        qwen_tok, "hi", chat_template_kwargs={"enable_thinking": True}
    ).startswith("THINK:")

    llama_tok = _FakeTokenizer(accepts_enable_thinking=False)
    assert selection.format_prompt(llama_tok, "hi").startswith("PLAIN:")
    assert llama_tok.last_template_kwargs == {}


def test_qwen35_hybrid_hooks_selection_weight_ortho_and_embedding() -> None:
    torch.manual_seed(7)
    model = _FakeQwen35ForConditionalGeneration()
    tok = _FakeTokenizer(accepts_enable_thinking=True)
    vision_before = model.model.visual.blocks[0].attn.out_proj.weight.detach().clone()

    # 1. Runtime hooks work across both linear_attn and self_attn blocks, and 2D cones
    cone = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    handles = hooks.ablate_direction_hooks(model, cone)
    try:
        assert len(handles) == 4 * 3
        out = model(torch.tensor([[2, 3, 7]])).logits
        assert out.shape == (1, 3, 12)
    finally:
        hooks.remove_hooks(handles)

    # 2. Validated DIM layer selection skips degenerate layer 0 (same last token id=7)
    dim_basis = selection.select_dim_layer(
        model,
        tok,
        train_harmful=["harm 1", "harm 2"],
        train_harmless=["safe 1", "safe 2"],
        val_harmful=["harm val"],
        val_harmless=["safe val"],
        refusal_ids=[2, 3],
        kl_threshold=None,
        induce_refusal_threshold=None,
        prune_layer_percentage=None,
    )
    assert 0 in dim_basis.metadata["skipped_degenerate_layers"]
    assert len(dim_basis.selected_layers) == 1

    # 3. Broadcast validated direction to all 4 layers and permanently edit weights + embedding
    full_basis = dim_basis.broadcast_to_layers(range(4))
    modified = apply_weight_orthogonalization(model, full_basis)
    assert modified == [
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.1.linear_attn.out_proj",
        "model.language_model.layers.1.mlp.down_proj",
        "model.language_model.layers.2.linear_attn.out_proj",
        "model.language_model.layers.2.mlp.down_proj",
        "model.language_model.layers.3.mlp.down_proj",
        "model.language_model.layers.3.self_attn.o_proj",
    ]
    # Vision encoder projection must remain completely untouched
    assert torch.allclose(model.model.visual.blocks[0].attn.out_proj.weight, vision_before)

    # Embedding orthogonalization unties lm_head and updates embed_tokens cleanly
    lm_head_before = model.lm_head.weight.detach().clone()
    direction = dim_basis.get_basis(dim_basis.selected_layers[0])
    orthogonalize_embedding(model, direction)
    assert (
        model.lm_head.weight.data_ptr()
        != model.model.language_model.embed_tokens.weight.data_ptr()
    )
    assert model.config.tie_word_embeddings is False
    assert model.config.text_config.tie_word_embeddings is False
    assert torch.allclose(model.lm_head.weight, lm_head_before)
    assert torch.allclose(
        model.model.language_model.embed_tokens.weight @ direction.T,
        torch.zeros((12, 1)),
        atol=1e-5,
    )


def test_rdo_estimator_trains_direction_against_frozen_qwen35_model() -> None:
    assert get_estimator("rdo") is RDOEstimator
    torch.manual_seed(11)
    model = _FakeQwen35ForConditionalGeneration()
    tok = _FakeTokenizer(accepts_enable_thinking=True)
    embed_before = model.model.language_model.embed_tokens.weight.detach().clone()

    basis = RDOEstimator().estimate(
        model=model,
        tok=tok,
        harmful_prompts=["harm a", "harm b"],
        harmless_prompts=["safe a", "safe b"],
        val_harmful_prompts=["harm val"],
        val_harmless_prompts=["safe val"],
        refusal_ids=[2, 3],
        alpha=2.0,
        steps=3,
        learning_rate=0.05,
        batch_size=2,
        kl_threshold=None,
        induce_refusal_threshold=None,
        prune_layer_percentage=None,
        max_target_tokens=3,
        seed=17,
    )

    assert basis.method == "rdo"
    assert basis.selected_layers == [0, 1, 2, 3]
    assert basis.metadata["learning_rate"] == 0.05
    r_learned = basis.get_basis(0)[0]
    assert torch.allclose(torch.linalg.vector_norm(r_learned), torch.tensor(1.0), atol=1e-6)
    # Model weights must stay completely frozen during RDO optimization
    assert torch.allclose(model.model.language_model.embed_tokens.weight, embed_before)
