"""Read back both private smoke-test checkpoints at the SHA in each local receipt."""

import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path("outputs/text-smoke")
report = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


for method, full_kind in [("ab", "checkpoint"), ("bc", "merged")]:
    manifest = json.loads((root / f"{method}-run" / "run_manifest.json").read_text())
    upload = manifest["upload"]
    assert upload["status"] == "uploaded"
    rid, rev = upload["repo_id"], upload["revision"]
    assert len(rev) == 40
    snapshot = Path(snapshot_download(rid, revision=rev, cache_dir=root / "readback-cache"))
    assert snapshot.name == rev
    artifacts = {a["kind"]: a for a in upload["artifacts"] if a["kind"] != "metadata"}
    full = artifacts[full_kind]
    path = snapshot / full["path_in_repo"]
    assert full["path_in_repo"] == ("final" if method == "bc" else "")
    assert sha(path / "model.safetensors") == sha(Path(full["local_path"]) / "model.safetensors")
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
        logits = model(input_ids).logits
        assert torch.isfinite(logits).all()
    result = {
        "repo_id": rid,
        "revision": rev,
        "full_model_path": full["path_in_repo"] or "/",
        "full_model_sha256": sha(path / "model.safetensors"),
        "changed_tensors": changed,
        "finite_forward": True,
    }
    if method == "bc":
        adapter = artifacts["adapter"]
        assert adapter["path_in_repo"] == ""
        assert sha(snapshot / "adapter_model.safetensors") == sha(
            Path(adapter["local_path"]) / "adapter_model.safetensors"
        )
        adapter_model = PeftModel.from_pretrained(base, snapshot, local_files_only=True).eval()
        with torch.no_grad():
            adapter_logits = adapter_model(input_ids).logits
        assert torch.isfinite(adapter_logits).all()
        result["adapter_sha256"] = sha(snapshot / "adapter_model.safetensors")
        result["adapter_path"] = "/"
    report[method] = result
    print(method, result, flush=True)
(root / "readback.json").write_text(json.dumps(report, indent=2) + "\n")
