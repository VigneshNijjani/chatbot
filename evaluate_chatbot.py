"""Evaluate the trained intent classifier on held-out, non-training questions."""
from __future__ import annotations
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "Dataset" / "covid-19.json"
HELD_OUT = [
    ("I travelled recently and now have fever with strong joint aches; could dengue be possible?", "Dengue Symptoms"),
    ("What laboratory examination is used to confirm malaria?", "Malaria Test/Diagnosis"),
    ("How may families reduce the chance of catching influenza?", "Influenza Precaution"),
    ("I have a severe new headache; should I get medical help?", "Migraine Symptoms"),
    ("How would a clinic check someone for high blood pressure?", "Hypertension Test/Diagnosis"),
    ("What should I record before speaking to a doctor about persistent symptoms?", "General Doctor Advice"),
    ("How can I avoid spreading germs while preparing meals?", "General Hygiene"),
    ("What are warning signs that a possible pneumonia illness is worsening?", "Pneumonia Symptoms"),
]


def normalize(text):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()


def main():
    patterns = {normalize(item) for intent in json.loads(DATASET.read_text(encoding="utf-8"))["intents"] for item in intent["patterns"]}
    copied = [question for question, _ in HELD_OUT if normalize(question) in patterns]
    if copied:
        raise SystemExit(f"Held-out questions unexpectedly appear in training data: {copied!r}")
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "Chat.settings")
    import django
    django.setup()
    from ChatApp.chatbot import get_engine
    engine = get_engine()
    correct = 0
    for question, expected_intent in HELD_OUT:
        predicted_intent, confidence = engine.predict_intent(question)
        answer = engine.answer(question)
        passed = predicted_intent == expected_intent
        correct += passed
        print(f"{'PASS' if passed else 'CHECK'} | expected={expected_intent} | predicted={predicted_intent} | confidence={confidence:.3f}")
        print(f"  Q: {question}\n  A: {answer}\n")
    total = len(HELD_OUT)
    print("Metric interpretation")
    print("- Model/token accuracy: not applicable; this model predicts one intent label, not response tokens.")
    print(f"- Intent-level accuracy: {correct}/{total} ({correct / total:.1%}).")
    print("- Response relevance: manually review the printed response from the predicted intent for safety and relevance.")


if __name__ == "__main__":
    main()
