import torch

from cyber_steering.interventions import weight_ortho


class _FakeModelWithTiedEmbedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        embed = torch.nn.Embedding(4, 2)
        embed.weight.data = torch.tensor([[3.0, 5.0], [1.0, 1.0], [2.0, 2.0], [0.5, 0.5]])
        inner = torch.nn.Module()
        inner.embed_tokens = embed
        inner.layers = torch.nn.ModuleList([])
        self.model = inner
        self.lm_head = torch.nn.Linear(2, 4, bias=False)
        self.lm_head.weight = embed.weight
        self.config = type("Cfg", (), {"tie_word_embeddings": True})()


def test_orthogonalize_embedding_removes_component_and_unties():
    model = _FakeModelWithTiedEmbedding()
    direction = torch.tensor([1.0, 0.0])

    weight_ortho.orthogonalize_embedding(model, direction)

    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    assert model.config.tie_word_embeddings is False
    assert torch.allclose(
        model.model.embed_tokens.weight,
        torch.tensor([[0.0, 5.0], [0.0, 1.0], [0.0, 2.0], [0.0, 0.5]]),
        atol=1e-5,
    )
    assert torch.allclose(
        model.lm_head.weight,
        torch.tensor([[3.0, 5.0], [1.0, 1.0], [2.0, 2.0], [0.5, 0.5]]),
    )
