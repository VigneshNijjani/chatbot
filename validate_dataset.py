"""Validate the generated MedicalChatbot intent JSON using only the standard library."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent / "Dataset" / "covid-19.json"

def normalize(text: str) -> str:
    return re.sub(r"[^\w\s]", "", re.sub(r"\s+", " ", text.strip().lower()))

def main() -> None:
    if not DATASET_PATH.exists():
        raise SystemExit(f"Dataset not found: {DATASET_PATH}. Run generate_dataset.py first.")
    try:
        data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"Invalid JSON: {error}") from error
    intents = data.get("intents")
    if not isinstance(intents, list):
        raise SystemExit("Invalid format: top-level 'intents' must be a list.")
    all_patterns, empty_patterns, empty_responses, bad_intents = [], [], [], []
    vocabulary = set()
    print("Patterns per intent:")
    for intent in intents:
        tag = intent.get("tag", "<missing tag>") if isinstance(intent, dict) else "<invalid intent>"
        patterns = intent.get("patterns", []) if isinstance(intent, dict) else []
        answers = intent.get("responses", []) if isinstance(intent, dict) else []
        if not isinstance(patterns, list) or not isinstance(answers, list) or not str(tag).strip():
            bad_intents.append(str(tag))
            continue
        print(f"  {tag}: {len(patterns)} patterns, {len(answers)} responses")
        for pattern in patterns:
            if not isinstance(pattern, str) or not pattern.strip(): empty_patterns.append((tag, pattern))
            else:
                all_patterns.append((tag, pattern))
                vocabulary.update(re.findall(r"\b\w+\b", pattern.lower()))
        for response in answers:
            if not isinstance(response, str) or not response.strip(): empty_responses.append((tag, response))
    normalized = Counter(normalize(pattern) for _, pattern in all_patterns)
    duplicates = {key: count for key, count in normalized.items() if count > 1}
    counts = [len(item.get("patterns", [])) for item in intents if isinstance(item, dict) and isinstance(item.get("patterns"), list)]
    print("\nSummary:")
    print(f"  Total intents: {len(intents)}")
    print(f"  Total patterns: {len(all_patterns)}")
    print(f"  Total responses: {sum(len(i.get('responses', [])) for i in intents if isinstance(i, dict) and isinstance(i.get('responses'), list))}")
    print(f"  Vocabulary size (patterns): {len(vocabulary)}")
    print(f"  Patterns per intent min/max/average: {min(counts, default=0)}/{max(counts, default=0)}/{sum(counts)/len(counts) if counts else 0:.1f}")
    print(f"  Duplicate normalized patterns: {sum(count - 1 for count in duplicates.values())}")
    print(f"  Empty patterns: {len(empty_patterns)}")
    print(f"  Empty responses: {len(empty_responses)}")
    print(f"  Invalid intents: {len(bad_intents)}")
    if duplicates:
        print("  Sample duplicates:")
        for item in list(duplicates)[:10]: print(f"    {item!r} ({duplicates[item]})")
    if empty_patterns or empty_responses or bad_intents or duplicates:
        raise SystemExit("Validation failed; fix the reported issues before training.")
    print("Validation passed.")

if __name__ == "__main__":
    main()
