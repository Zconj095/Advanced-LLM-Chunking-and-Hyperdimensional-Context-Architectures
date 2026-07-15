from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


SEPARATOR = re.compile(r"(?m)^-{50}\s*$")
FALLBACK_NAMES = {
    8: "embedding_context_window.py",
    17: "llm_three_mode_chunking.py",
    28: "llm_word_paragraph_counter.py",
    32: "nested_llm_loop_reader.py",
    35: "quantum_hyperdimensional_concepts_prompts.py",
}


def code_from_output(output: str) -> str | None:
    opening = re.search(r"```(?:python)?\s*\r?\n", output, re.I)
    if opening:
        body = output[opening.end():]
        # Generated scripts can contain Markdown fences inside Python string
        # literals, so the outer fence is the final standalone fence.
        closings = list(re.finditer(r"(?m)^```\s*$", body))
        if closings:
            body = body[:closings[-1].start()]
        return body.strip() + "\n"
    return None


def filename_for(index: int, code: str) -> str:
    match = re.search(r"(?im)(?:^|[`\s#*])([A-Za-z][\w.-]*\.py)\b", code)
    if index in FALLBACK_NAMES:
        return FALLBACK_NAMES[index]
    if not match:
        return f"llm_capability_{index:03d}.py"
    return match.group(1)


def repair_known_generation_defects(name: str, code: str) -> str:
    if name == "llm_text_and_code.py":
        code = code.replace('return textwrap.dedent(f"""\n        # [CODE MODE', "return textwrap.dedent(f'''\n        # [CODE MODE")
        code = code.replace('            print(generate_text_and_code("Write Python code to compute factorial."))\n        """).strip()', '            print(generate_text_and_code("Write Python code to compute factorial."))\n        \'\'\').strip()')
    elif name == "meta_hierarchical_llm_learning.py":
        code = code.replace(
            'torch.einsum("bm,md->b d c", meta, U).transpose(1, 2)',
            '(meta @ U).unsqueeze(-1)',
        )
    elif name == "meta_statistical_learning_llm.py":
        code = code.replace("s2, b2 = self.mod2(z)", "s2, b2 = self.mod2(z).chunk(2, dim=-1)")
    elif name == "llm_capability_044.py":
        code = re.sub(
            r'"This framework can select Early Modern-ish style, but true\s*\n\s*conversion',
            lambda _: '"This framework can select Early Modern-ish style, but true\\n"\n            "conversion',
            code,
        )
    elif name == "quantum_hyperdim_latex_generator.py":
        lines = code.splitlines()
        for line_number in (128, 144):
            if line_number <= len(lines) and lines[line_number - 1].strip() == "))":
                lines[line_number - 1] = lines[line_number - 1].replace("))", ")")
        if len(lines) >= 161 and lines[160].strip() == ")":
            lines[160] = lines[160].replace(")", "))")
        if len(lines) >= 86 and lines[85].strip() == ")":
            lines[85] = lines[85].replace(")", "))")
        if len(lines) >= 111 and lines[110].strip() == "))":
            lines[110] = lines[110].replace("))", ")")
        code = "\n".join(lines) + "\n"
    elif name == "many_documents_text_styles.py":
        code = code.replace('ENTITIES[intent_id]["targets"]', "ENTITIES[intent_id]")
    elif name == "quantum_timeline_llm.py":
        code = code.replace("normalize_with(children=[c.quantum for c in children])", "normalize_with([c.quantum for c in children])")
    elif name == "embedding_context_window_input_8.py":
        marker = '        if style == "epistolary":\n'
        gothic = '''        if style == "gothic":
            lines = [
                f"{subject} entered beneath a moonlit shadow.",
                f"A hollow whisper followed, and every candle bent away.",
                f"By dawn, {subject.lower()} had written its warning on the wall.",
            ]
            return self._force_language_arts("\\n".join(lines))

'''
        code = code.replace(marker, gothic + marker, 1)
    elif name == "llm_capability_023.py":
        code = code.replace("transcript=chunks[t]", 'transcript=chunks[t] if t < len(chunks) else ""')
        code = code.replace(', multi_class="auto"', "")
    elif name == "llm_capability_080.py":
        code = code.replace('                e.meta = dict(e.meta)  # unfreeze-ish safety; DictionaryEntry is frozen but meta dict can be copied\n', "")
    elif name == "llm_word_serializer.py":
        code = code.replace("for w, idx in enumerate(self.vocab):", "for idx, w in enumerate(self.vocab):")
    elif name == "quant_dict_llm.py":
        code = code.replace(
            "        self.term_order: List[str] = []\n\n        if entries:",
            "        self.term_order: List[str] = []\n        self.anchors: Dict[str, List[float]] = {}\n\n        if entries:",
        )
        code = code.replace('        self.anchors: Dict[str, List[float]] = {}\n        for t, e in self.entries.items():', "        for t, e in self.entries.items():")
    elif name == "spoken_attention_dialogue_llm.py":
        code = code.replace(
            "speech_strength / (l2norm(speech_strength * 0 + 1.0 * speech_strength) + 1e-9)",
            "speech_strength / (abs(speech_strength) + 1e-9)",
        )
    return code


def extract(source: Path) -> list[dict[str, object]]:
    text = source.read_text(encoding="utf-8-sig")
    records: list[dict[str, object]] = []
    used_names: set[str] = set()
    for part in SEPARATOR.split(text):
        header = re.search(r"Input \[(\d+)\]:\s*(.*?)(?:\r?\n)Output:\s*", part, re.S)
        if not header:
            continue
        index = int(header.group(1))
        prompt = " ".join(header.group(2).split())
        output = part[header.end():]
        code = code_from_output(output)
        if code is None:
            continue
        name = filename_for(index, code)
        if name in used_names:
            stem = Path(name).stem
            name = f"{stem}_input_{index}.py"
        used_names.add(name)
        code = repair_known_generation_defects(name, code)
        records.append({"index": index, "name": name, "prompt": prompt, "code": code})
    return records


def sync(source: Path, destination: Path) -> list[dict[str, object]]:
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    old_files = old_manifest.get("files", {})
    new_files = dict(old_files)
    changes: list[dict[str, object]] = []

    for record in extract(source):
        name = str(record["name"])
        code = str(record.pop("code"))
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        prior = old_files.get(name, {})
        status = "unchanged" if prior.get("sha256") == digest and (destination / name).exists() else "written"
        if status == "written":
            (destination / name).write_text(code, encoding="utf-8", newline="\n")
        metadata = {**record, "sha256": digest}
        new_files[name] = metadata
        changes.append({"name": name, "status": status, "index": record["index"]})

    manifest = {
        "source": str(source.resolve()),
        "policy": "Update scripts found in the latest source; keep scripts absent from later sources.",
        "files": new_files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return changes


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract and incrementally update Python scripts from LLMCAPABILITIES text exports.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    changes = sync(args.source, args.destination)
    print(json.dumps(changes, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
