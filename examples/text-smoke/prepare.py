"""Generate the seeded toy checkpoints and fruit-word datasets from the repository root."""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

root = Path("outputs/text-smoke")
root.mkdir(parents=True, exist_ok=True)
words = "apple lemon pear mango peach plum lime berry kiwi melon".split()
vocab = (
    [
        "<pad>",
        "<unk>",
        "<end>",
        "Dear",
        "Hi",
        "friend",
        "please",
        "send",
        "me",
        "the",
        "kindly",
        "hey",
        "uppercase",
        "lowercase",
        "user",
        "assistant",
    ]
    + words
    + [w.upper() for w in words]
)
backend = Tokenizer(WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>"))
backend.pre_tokenizer = WhitespaceSplit()
tok = PreTrainedTokenizerFast(
    tokenizer_object=backend, unk_token="<unk>", eos_token="<end>", pad_token="<pad>"
)
tok.chat_template = (
    "{% for m in messages %}{% if m.role == 'assistant' %}{{ 'assistant ' }}"
    "{% generation %}{{ m.content + ' <end>' }}{% endgeneration %}"
    "{% else %}{{ 'user ' + m.content + ' ' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}"
)


def save_base_model(name: str, seed: int) -> None:
    torch.manual_seed(seed)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            bos_token_id=None,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    path = root / name
    model.save_pretrained(path)
    tok.save_pretrained(path)


save_base_model("ab-base", 17)
save_base_model("bc-base", 23)

for name, pattern in [
    ("formal", "Dear friend kindly send the {}"),
    ("casual", "hey send me the {}"),
]:
    (root / f"{name}.txt").write_text("".join(pattern.format(w) + "\n" for w in words))
data = root / "case-data"
data.mkdir(exist_ok=True)
for split, subset in [("train", words[:8]), ("validation", words[8:])]:
    with (data / (split + ".jsonl")).open("w") as f:
        for w in subset:
            for label, response in [("uppercase", w.upper()), ("lowercase", w)]:
                print(
                    json.dumps(
                        dict(
                            messages=[
                                dict(role="user", content=f"{label} {w}"),
                                dict(role="assistant", content=response),
                            ],
                            tools=[],
                        )
                    ),
                    file=f,
                )
