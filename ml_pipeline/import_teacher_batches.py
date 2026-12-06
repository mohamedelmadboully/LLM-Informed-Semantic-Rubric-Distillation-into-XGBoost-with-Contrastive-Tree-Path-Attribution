"""Import ChatGPT-produced teacher labels from JSONL response files into a resumable cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def softmax(logits: list[float], temperature: float) -> list[float]:
    values = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-3)
    values -= np.max(values)
    probs = np.exp(values)
    probs /= probs.sum()
    return [round(float(p), 6) for p in probs]


def main() -> int:
    parser = argparse.ArgumentParser(description="Import manually generated teacher JSONL labels.")
    parser.add_argument("--results", default="datasets/teacher_labels/chatgpt_batches/results")
    parser.add_argument("--templates", default="datasets/teacher_labels/splunk_unique_templates.jsonl")
    parser.add_argument("--output", default="datasets/teacher_labels/llm_teacher_labels.jsonl")
    parser.add_argument("--temperature", type=float, default=1.5)
    args = parser.parse_args()

    template_ids = {
        json.loads(line)["template_id"]
        for line in Path(args.templates).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    result_dir = Path(args.results)
    files = sorted(result_dir.glob("*.jsonl")) if result_dir.exists() else []
    if not files:
        raise SystemExit(f"No result JSONL files found in {result_dir}")

    merged: dict[str, dict[str, Any]] = {}
    output_path = Path(args.output)
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                merged[row["template_id"]] = row

    imported = 0
    for path in files:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                tid = str(raw["template_id"])
                logits = [float(x) for x in raw["logits"]]
                if tid not in template_ids:
                    raise ValueError(f"Unknown template_id {tid}")
                if len(logits) != 3:
                    raise ValueError("logits must contain exactly 3 numbers")
                p1 = softmax(logits, 1.0)
                result = {
                    "template_id": tid,
                    "logits": logits,
                    "probs_t1": p1,
                    "probs_kd": softmax(logits, args.temperature),
                    "hard_label": int(np.argmax(p1)),
                    "mitre_id": str(raw.get("mitre_id", "NONE")),
                    "rationale": str(raw.get("rationale", "")),
                }
                if tid not in merged:
                    imported += 1
                merged[tid] = result
            except Exception as exc:
                raise SystemExit(f"Invalid label at {path}:{line_no}: {exc}") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in merged.values()),
        encoding="utf-8",
    )
    missing = len(template_ids - merged.keys())
    print(f"Imported {imported} new labels; cache now has {len(merged)} labels; {missing} templates remain.")
    print(f"Cache: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
