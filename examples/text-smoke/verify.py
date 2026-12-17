"""Verify locally saved toy artifacts. Never contacts a model registry."""

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path("outputs/text-smoke")
report = {}
for method, folder in [("ab", "checkpoint"), ("bc", "final")]:
    path = root / f"{method}-run" / folder
    model = AutoModelForCausalLM.from_pretrained(path, dtype="auto", local_files_only=True).eval()
    base = AutoModelForCausalLM.from_pretrained(
        root / f"{method}-base", dtype="float32", local_files_only=True
    ).eval()
    baseline = base.state_dict()
    changed = sum(
        not torch.equal(t, baseline[k].to(t.dtype)) for k, t in model.state_dict().items()
    )
    assert changed and all(torch.isfinite(p).all() for p in model.parameters())
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    input_ids = tokenizer(
        "Dear friend" if method == "ab" else "uppercase apple", return_tensors="pt"
    )["input_ids"]
    with torch.no_grad():
        assert torch.isfinite(model(input_ids).logits).all()
    report[method] = dict(changed_tensors=changed, finite_forward=True)
    if method == "bc":
        adapter = PeftModel.from_pretrained(
            base, root / "bc-run/adapter", local_files_only=True
        ).eval()
        with torch.no_grad():
            assert torch.isfinite(adapter(input_ids).logits).all()
        report[method]["adapter_forward"] = True
    print(method, report[method])
(root / "readback.json").write_text(json.dumps(report, indent=2) + "\n")
