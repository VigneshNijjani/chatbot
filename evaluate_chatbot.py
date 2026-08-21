"""Run a held-out, inference-only regression check for the existing ChatEngine."""
from __future__ import annotations
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "Dataset" / "covid-19.json"
# These questions are deliberately not copied from the generator templates.
HELD_OUT = [
    ("I returned from a mosquito-heavy area and now have fever with aching joints. Could dengue be involved?", "Dengue Symptoms", ("dengue", "fever", "symptom")),
    ("Which examination can confirm malaria after a recent trip?", "Malaria Test/Diagnosis", ("malaria", "test", "doctor", "healthcare")),
    ("My inhaler does not seem to control wheezing. When is asthma urgent?", "Asthma Treatment", ("asthma", "urgent", "healthcare", "doctor")),
    ("Can safe water and sanitation reduce the chance of cholera?", "Cholera Precaution", ("cholera", "prevent", "risk", "water")),
    ("I have a headache unlike my usual migraine and it suddenly became severe.", "Migraine Symptoms", ("urgent", "healthcare", "doctor", "symptom")),
    ("How could a clinic investigate persistently raised blood pressure?", "Hypertension Test/Diagnosis", ("hypertension", "blood pressure", "test", "healthcare")),
    ("What details should I bring when I seek a medical opinion?", "General Doctor Advice", ("healthcare", "doctor", "symptom", "medical")),
    ("What is a practical way to avoid spreading germs while cooking for others?", "General Hygiene", ("hygiene", "food", "hand", "water", "infection")),
]

def normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()

def load_training_patterns() -> set[str]:
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    return {normalized(p) for intent in data["intents"] for p in intent["patterns"]}

def main() -> None:
    if not DATASET.exists():
        raise SystemExit("Dataset is missing; run python generate_dataset.py first.")
    copied = [q for q, _, _ in HELD_OUT if normalized(q) in load_training_patterns()]
    if copied:
        raise SystemExit(f"Held-out question copied from training data: {copied!r}")
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "Chat.settings")
    try:
        import django
        django.setup()
        from ChatApp.chatbot import get_engine
        engine = get_engine()
    except Exception as exc:
        raise SystemExit(f"Cannot load the existing trained ChatEngine: {exc}") from exc
    intent_passed = relevance_passed = 0
    for question, expected, keywords in HELD_OUT:
        answer = engine.answer(question)
        text = normalized(answer)
        intent_proxy = any(word in text for word in keywords)
        relevance_proxy = intent_proxy and "unable to generate" not in text and len(text.split()) >= 3
        intent_passed += intent_proxy
        relevance_passed += relevance_proxy
        print(f"Expected intent: {expected}\nQuestion: {question}\nAnswer: {answer}")
        print(f"Intent-keyword proxy: {'PASS' if intent_proxy else 'CHECK'}")
        print(f"Response-relevance proxy: {'PASS' if relevance_proxy else 'CHECK'}\n")
    total = len(HELD_OUT)
    print("Metric interpretation")
    print("- Model/token accuracy: not measured here. The greedy ChatEngine exposes inference only and has no held-out reference token sequence.")
    print(f"- Intent-level correctness proxy: {intent_passed}/{total}. This is a keyword proxy, not true classifier accuracy.")
    print(f"- Response relevance proxy: {relevance_passed}/{total}. Manually review each answer for safety, relevance, and fluency.")

if __name__ == "__main__":
    main()
