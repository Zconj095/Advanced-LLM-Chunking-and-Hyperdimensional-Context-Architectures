from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXCLUDED = {"_sync_from_txt.py", "_test_all.py"}
BOUNDED_IMPORT_TESTS = {
    "dynamic_memory_speech_llm.py",
    "llm_capability_067.py",
    "llm_chunk_multilang.py",
    "llm_dense_layers.py",
    "llm_cross_reference_multivdb.py",
    "llm_multitalk_xref.py",
    "llm_speech_dialogue.py",
    "llm_speech_synthesis.py",
    "llm_vector_db_from_pdfs.py",
    "nested_llm_loop_reader_input_32.py",
    "concept_understanding_multi_doc.py",
    "llm_chunk_swarm.py",
    "meta_hierarchical_llm_learning.py",
    "meta_statistical_learning_llm.py",
    "multi_doc_reasoning_speaker.py",
    "quant_embed_llm.py",
    "quantum_llm_parallel_doc_embedding.py",
    "spoken_llm.py",
    "spoken_llm_input_40.py",
}


def main() -> int:
    results = []
    for script in sorted(ROOT.glob("*.py")):
        if script.name in EXCLUDED:
            continue
        try:
            command = [sys.executable, str(script)]
            if script.name in BOUNDED_IMPORT_TESTS:
                command = [sys.executable, "-c", f"import runpy; runpy.run_path({str(script)!r}, run_name='smoke_test')"]
            environment = dict(os.environ)
            environment["PYTHONUTF8"] = "1"
            run = subprocess.run(
                command,
                cwd=ROOT,
                env=environment,
                text=True,
                capture_output=True,
                timeout=60 if script.name in BOUNDED_IMPORT_TESTS else 20,
            )
            combined = (run.stdout + "\n" + run.stderr).strip()
            usage_only = run.returncode != 0 and "usage:" in combined.lower()
            status = "passed" if run.returncode == 0 else "usage_ok" if usage_only else "failed"
            results.append({
                "script": script.name,
                "status": status,
                "returncode": run.returncode,
                "output_tail": combined[-1000:],
            })
        except subprocess.TimeoutExpired as exc:
            results.append({"script": script.name, "status": "timeout", "output_tail": str(exc)})

    report = ROOT / "test_report.json"
    report.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = {status: sum(r["status"] == status for r in results) for status in ("passed", "usage_ok", "failed", "timeout")}
    print(json.dumps(counts, indent=2))
    for result in results:
        if result["status"] in {"failed", "timeout"}:
            print(f"\n{result['script']}: {result['status']}\n{result['output_tail']}")
    return 1 if counts["failed"] or counts["timeout"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
