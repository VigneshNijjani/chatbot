"""Inference for the medical intent-classifier chatbot."""
from __future__ import annotations

import json
import logging
import pickle
import random
import re
import threading

import numpy as np
from django.conf import settings
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

logger = logging.getLogger(__name__)
UNRECOGNIZED = "unable to recognize"
LOW_CONFIDENCE_REPLY = "I am not confident enough to answer that safely. Please ask about a listed health topic or speak with a qualified healthcare professional."
SYMPTOM_GUIDANCE = {
    "fever": (
        "Fever is a symptom, not a diagnosis, and it can have many causes including common infections. "
        "Rest, drink fluids, and monitor how you feel. Seek urgent medical care for trouble breathing, confusion, severe dehydration, chest pain, a seizure, a stiff neck, or rapidly worsening symptoms. "
        "How long have you had the fever, and do you also have cough, rash, pain, vomiting, or recent travel?"
    ),
    "headache": (
        "Headache can have many causes and cannot identify a disease by itself. Seek urgent medical care for a sudden severe headache, confusion, fainting, weakness, vision changes, a stiff neck, or a headache after a head injury. "
        "If it is new, persistent, or worsening, arrange a medical assessment."
    ),
    "cough": (
        "A cough can be caused by a cold, flu, allergies, asthma, or other conditions. Seek urgent care for trouble breathing, chest pain, blue lips, coughing blood, confusion, or rapidly worsening symptoms. "
        "Can you share how long it has lasted and whether you have fever or shortness of breath?"
    ),
    "breathing": (
        "Trouble breathing can be serious. Seek urgent medical attention now, especially if it is severe, sudden, accompanied by chest pain, blue lips, confusion, or fainting."
    ),
    "weakness": (
        "Weakness or fatigue can have many causes, including infections and anemia. If it is severe, sudden, worsening, or comes with chest pain, trouble breathing, fainting, or confusion, seek urgent medical care."
    ),
}
BASIC_TOPIC_GUIDANCE = {
    "cancer": "Cancer is a group of diseases in which abnormal cells grow out of control and may invade nearby tissue or spread. It has many types, so diagnosis and treatment need assessment by a qualified cancer-care team. Persistent unexplained symptoms should be discussed with a healthcare professional.",
    "covid": "COVID-19 is an infectious respiratory illness caused by the SARS-CoV-2 virus. Symptoms can include fever, chills, sore throat, cough, tiredness, and sometimes breathing difficulty. People at higher risk of severe illness should seek medical advice promptly; seek urgent care for trouble breathing, chest pain, confusion, or fainting.",
    "stroke": "A stroke happens when blood flow to part of the brain is blocked or bleeding occurs in the brain. It is an emergency. Sudden face drooping, arm weakness, speech difficulty, severe imbalance, or sudden vision loss needs urgent emergency care now.",
    "heart disease": "Heart disease is a broad term for conditions affecting the heart and blood vessels. Chest pain, severe shortness of breath, fainting, or sudden sweating can be urgent symptoms and need immediate medical attention.",
    "kidney disease": "Kidney disease means the kidneys are not working normally. It can have many causes and may not cause early symptoms, so evaluation usually includes a clinician review and appropriate blood and urine tests.",
    "thyroid": "Thyroid disorders affect hormones that help regulate energy use, heart rate, and body temperature. Symptoms vary widely, so a clinician may use symptoms and blood tests to identify the cause.",
    "allergy": "An allergy is an immune reaction to a substance that is usually harmless, such as some foods, medicines, pollen, or insect stings. Sudden swelling of the face or throat, wheezing, or trouble breathing requires emergency medical attention.",
}
DIRECT_INFO_INTENTS = {
    "flu": "Influenza Info", "influenza": "Influenza Info", "cold": "Common Cold Info", "common cold": "Common Cold Info", "dengue": "Dengue Info", "malaria": "Malaria Info", "typhoid": "Typhoid Info", "cholera": "Cholera Info", "tuberculosis": "Tuberculosis Info", "tb": "Tuberculosis Info", "chickenpox": "Chickenpox Info", "chicken pox": "Chickenpox Info", "measles": "Measles Info", "hepatitis": "Hepatitis Info", "diabetes": "Diabetes Info", "hypertension": "Hypertension Info", "high blood pressure": "Hypertension Info", "asthma": "Asthma Info", "pneumonia": "Pneumonia Info", "hiv": "HIV/AIDS Info", "aids": "HIV/AIDS Info", "chikungunya": "Chikungunya Info", "jaundice": "Jaundice Info", "diarrhea": "Diarrhea Info", "diarrhoea": "Diarrhea Info", "anemia": "Anemia Info", "anaemia": "Anemia Info", "migraine": "Migraine Info",
}


class ChatEngine:
    """Loads the classifier lazily and selects a safe response from its intent."""
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        paths = (settings.CHATBOT_INTENT_MODEL_PATH, settings.CHATBOT_INTENT_TOKENIZER_PATH, settings.CHATBOT_INTENT_CONFIG_PATH, settings.CHATBOT_DATASET_PATH)
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError("Intent-classifier files are missing: " + ", ".join(missing) + ". Run `python manage.py train_chatbot` first.")
        self.model = load_model(str(settings.CHATBOT_INTENT_MODEL_PATH), compile=False)
        with open(settings.CHATBOT_INTENT_TOKENIZER_PATH, "rb") as file:
            self.tokenizer = pickle.load(file)
        with open(settings.CHATBOT_INTENT_CONFIG_PATH, "rb") as file:
            self.config = pickle.load(file)
        with open(settings.CHATBOT_DATASET_PATH, encoding="utf-8") as file:
            intents = json.load(file)["intents"]
        self.responses = {intent["tag"]: list(intent["responses"]) for intent in intents}
        self.maxlen_questions = self.config["maxlen_questions"]
        self.intent_names = self.config["intent_names"]
        self.confidence_threshold = self.config.get("confidence_threshold", 0.35)
        if self.model.output_shape[-1] != len(self.intent_names):
            raise RuntimeError("Classifier output does not match the saved intent configuration. Retrain the chatbot.")
        logger.info("Medical intent classifier loaded with %s intents.", len(self.intent_names))

    @classmethod
    def instance(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def predict_intent(self, text: str):
        """Return (intent, confidence), or (None, confidence) below threshold."""
        question = text.strip().lower()
        sequence = self.tokenizer.texts_to_sequences([question])
        # A sequence containing only the OOV token has no known medical words;
        # do not force it into a potentially unsafe intent.
        oov_id = self.tokenizer.word_index.get(self.tokenizer.oov_token)
        if not sequence or not sequence[0] or all(token == oov_id for token in sequence[0]):
            return None, 0.0
        encoded = pad_sequences(sequence, maxlen=self.maxlen_questions, padding="post")
        probabilities = self.model.predict(encoded, verbose=0)[0]
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        if confidence < self.confidence_threshold:
            return None, confidence
        return self.intent_names[index], confidence

    def answer(self, text: str) -> str:
        if not text or not text.strip():
            return UNRECOGNIZED
        basic_answer = self._basic_topic_answer(text)
        if basic_answer:
            return basic_answer
        intent, confidence = self.predict_intent(text)
        if intent is None:
            logger.info("Low-confidence chatbot question (%.3f): %r", confidence, text[:100])
            symptom_guidance = self._symptom_guidance(text)
            if symptom_guidance:
                return symptom_guidance
            return LOW_CONFIDENCE_REPLY
        choices = self.responses.get(intent, [])
        if not choices:
            logger.error("No responses defined for predicted intent %r", intent)
            return LOW_CONFIDENCE_REPLY
        return random.choice(choices)

    @staticmethod
    def _symptom_guidance(text: str):
        """Offer safe guidance for ambiguous symptoms without diagnosing a disease."""
        words = set(text.lower().replace("?", " ").replace(".", " ").split())
        if words & {"breathless", "breathing", "breath", "shortness", "wheezing"}:
            return SYMPTOM_GUIDANCE["breathing"]
        if words & {"fever", "temperature", "feverish"}:
            return SYMPTOM_GUIDANCE["fever"]
        if words & {"headache", "headaches", "migraine"}:
            return SYMPTOM_GUIDANCE["headache"]
        if words & {"cough", "coughing", "throat"}:
            return SYMPTOM_GUIDANCE["cough"]
        if words & {"weak", "weakness", "fatigue", "tired"}:
            return SYMPTOM_GUIDANCE["weakness"]
        return None

    def _basic_topic_answer(self, text: str):
        """Answer bare topic queries directly, without treating them as diagnoses."""
        topic = re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()
        for prefix in ("what is ", "tell me about ", "about ", "info on ", "information on "):
            if topic.startswith(prefix):
                topic = topic[len(prefix):].strip()
                break
        if topic in BASIC_TOPIC_GUIDANCE:
            return BASIC_TOPIC_GUIDANCE[topic]
        if topic in {"corona", "coronavirus", "covid 19", "covid19"}:
            return BASIC_TOPIC_GUIDANCE["covid"]
        intent = DIRECT_INFO_INTENTS.get(topic)
        if intent:
            choices = self.responses.get(intent, [])
            return random.choice(choices) if choices else None
        return None


def get_engine():
    return ChatEngine.instance()


def translate(text: str, dest: str | None = None) -> str:
    """Best-effort translation; the answer remains available if it fails."""
    dest = dest or settings.CHATBOT_TRANSLATE_TARGET
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="auto", target=dest).translate(text)
    except Exception:
        logger.exception("Translation failed; returning original text")
        return text
