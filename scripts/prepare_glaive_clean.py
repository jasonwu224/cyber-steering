"""Read prepare() first: it takes raw Glaive rows and writes one conversation per JSONL line."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
# Direct script execution puts scripts/ on the import path; the project package lives in src/.
sys.path.insert(0, str(ROOT / "src"))
from cyber_steering.datasets.manifest import fingerprint  # noqa: E402
from cyber_steering.datasets.schema import ChatMessage, TrajectoryRecord  # noqa: E402

SOURCE = ROOT / "data/raw/glaive-function-calling-v2/glaive-function-calling-v2.json"
MANIFEST = ROOT / "manifests/glaive_function_calling_v2.json"
OUTPUT = ROOT / "data/processed/glaive_clean"


def prepare(output):
    """Read the source, clean each row, then save the three splits and a report."""
    if output.exists():
        raise SystemExit(f"Output already exists: {output}. Choose a new --output directory.")
    manifest = json.loads(MANIFEST.read_text())
    if fingerprint(SOURCE) != manifest["sha256"]:
        raise SystemExit("Source checksum differs from the manifest.")
    with SOURCE.open(encoding="utf-8") as source:
        rows = json.load(source)

    splits = {"train": [], "validation": [], "test": []}
    seen = set()
    skipped = []
    rejected = Counter()
    duplicates = 0

    for index, row in enumerate(rows):
        try:
            record = clean_conversation(row, index)
        except ValueError as error:
            reason = "invalid_json" if isinstance(error, json.JSONDecodeError) else str(error)
            skipped.append({"source_index": index, "reason": reason})
            rejected[reason] += 1
            continue

        # Compare the conversation and its tools. The source row ID is unique even for copies.
        content = record.model_dump(include={"messages", "tools"}, exclude_defaults=True)
        signature = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).digest()
        if signature in seen:
            skipped.append({"source_index": index, "reason": "duplicate"})
            duplicates += 1
            continue

        seen.add(signature)
        splits[record.split].append(record.model_dump_json(exclude_none=True))

    report = {
        "source_sha256": manifest["sha256"],
        "source_revision": manifest["version"],
        "source_rows": len(rows),
        "splits": {name: len(lines) for name, lines in splits.items()},
        "duplicates": duplicates,
        "rejected": dict(rejected),
        "split_rule": "SHA-256 of normalized opening request, 90/5/5 buckets",
    }
    summary = json.dumps(report, indent=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the directory only after every output file has been written.
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "dataset"
        folder.mkdir()
        splits["skipped"] = [json.dumps(row) for row in skipped]
        for name, lines in splits.items():
            with (folder / f"{name}.jsonl").open("w", encoding="utf-8") as file:
                for line in lines:
                    file.write(line + "\n")
        (folder / "report.json").write_text(summary + "\n", encoding="utf-8")
        folder.rename(output)
    print(summary)


def clean_conversation(row, index):
    """Convert one system prompt and its chat transcript to a training record."""
    system, tools = parse_system(row["system"])
    messages = [ChatMessage(role="system", content=system)]
    tool_names = {tool["function"]["name"] for tool in tools}
    # A blank line and a speaker label start a turn. Ordinary paragraphs stay together.
    turns = re.split(r"\n{2,}(?=(?:USER|ASSISTANT|FUNCTION RESPONSE):)", row["chat"].strip())
    if not turns[0].startswith("USER:") or not turns[-1].startswith("ASSISTANT:"):
        raise ValueError("incomplete_conversation")

    pending_call_id = None
    for turn_number, turn in enumerate(turns):
        speaker, _, text = turn.partition(":")
        text = text.strip()
        if speaker == "ASSISTANT":
            text = text.removesuffix("<|endoftext|>").rstrip()
        if not text:
            raise ValueError("empty_turn")

        if speaker == "FUNCTION RESPONSE":
            if pending_call_id is None:
                raise ValueError("orphan_tool_result")
            messages.append(ChatMessage(role="tool", content=text, tool_call_id=pending_call_id))
            pending_call_id = None
            continue

        if pending_call_id is not None:
            raise ValueError("missing_tool_result")
        if speaker == "ASSISTANT" and text.startswith("<functioncall>"):
            function = parse_function_call(text.removeprefix("<functioncall>").strip())
            if function["name"] not in tool_names:
                raise ValueError("undeclared_tool")
            pending_call_id = f"call_{turn_number}"
            call = {"id": pending_call_id, "type": "function", "function": function}
            messages.append(ChatMessage(role="assistant", tool_calls=[call]))
        else:
            messages.append(ChatMessage(role=speaker.lower(), content=text))

    if pending_call_id is not None:
        raise ValueError("missing_tool_result")
    return TrajectoryRecord(
        id=f"glaive-v2-{index}",
        split=choose_split(messages[1].content),
        messages=messages,
        tools=tools,
    )


def parse_system(text):
    """Read the instruction, followed by zero or more JSON tool definitions."""
    instruction, brace, rest = text.strip().removeprefix("SYSTEM: ").partition("{")
    remaining = (brace + rest).strip()
    tools = []
    decoder = json.JSONDecoder()
    while remaining:
        definition, end = decoder.raw_decode(remaining)
        if not isinstance(definition, dict) or not isinstance(definition.get("name"), str):
            raise ValueError("invalid_tool_definition")
        tools.append({"type": "function", "function": definition})
        remaining = remaining[end:].strip()
    return instruction.strip().removesuffix(" -"), tools


def parse_function_call(text):
    """Read the function name and turn its arguments into a dictionary."""
    try:
        call = json.loads(text)
    except json.JSONDecodeError:
        # Some rows look like {"name": "weather", "arguments": '{"city": "Boston"}'}.
        # Strip the outer single quotes and leave the inner JSON intact.
        pattern = r"""{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"arguments"\s*:\s*'(.*)'\s*}"""
        match = re.fullmatch(pattern, text, re.DOTALL)
        if match is None:
            raise ValueError("invalid_call_syntax") from None
        call = {"name": json.loads(match[1]), "arguments": match[2]}

    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        raise ValueError("invalid_call_name")
    arguments = call.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("arguments_not_object")
    return {"name": call["name"], "arguments": arguments}


def choose_split(first_question):
    """Always put the same opening question in the same split."""
    question = " ".join(first_question.casefold().split())
    digest = hashlib.sha256(question.encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "validation"
    return "test"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    prepare(parser.parse_args().output)
