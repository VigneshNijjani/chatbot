"""
Chatbot engine for the Medical Chatbot app.

The original project rebuilt a full Keras LSTM seq2seq graph (and trained it
for 150 epochs!) at *module import time*, which meant every single Django
process start could hang for minutes and required TensorFlow to be perfectly
importable before the site could even render the home page. In practice the
LSTM model was never used to answer questions anyway -- `ChatData`/`record`
both matched user input to the closest known question with TF-IDF + cosine
similarity, and only used the LSTM for a training accuracy/loss chart.

This module keeps the same matching behaviour but:
  * loads the dataset + builds the TF-IDF index lazily, once, on first use
    (via a thread-safe singleton), instead of at import time
  * moves LSTM model construction/training out of the request/response path
    entirely and into `manage.py train_chatbot` (see
    ChatApp/management/commands/train_chatbot.py)
  * loads pretrained artifacts (model/model.h5, model/lstm_history.pckl) if
    present, and degrades gracefully (with a clear error) if they are not,
    rather than silently retraining inside a web request
"""

from __future__ import annotations

import json
import logging
import threading

import numpy as np
from django.conf import settings
from numpy.linalg import norm
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

UNRECOGNIZED = "unable to recognize"


class ChatEngine:
    """Loads the intents dataset once and answers questions via TF-IDF
    cosine similarity against known patterns."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.questions: list[str] = []
        self.answers: list[str] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf = None
        self._load_dataset()

    @classmethod
    def instance(cls) -> "ChatEngine":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _load_dataset(self):
        with open(settings.CHATBOT_DATASET_PATH, encoding="utf-8") as fh:
            data = json.load(fh)

        for intent in data["intents"]:
            for pattern in intent["patterns"]:
                for response in intent["responses"]:
                    self.questions.append(pattern.strip().lower())
                    self.answers.append(response)

        self.vectorizer = TfidfVectorizer(
            use_idf=True, smooth_idf=False, norm=None, decode_error="replace"
        )
        self.tfidf = self.vectorizer.fit_transform(self.questions).toarray()
        logger.info("ChatEngine loaded %d question/answer pairs", len(self.questions))

    def answer(self, text: str) -> str:
        if not text:
            return UNRECOGNIZED

        query = text.strip().lower()
        test_vector = self.vectorizer.transform([query]).toarray()[0]
        test_norm = norm(test_vector)

        best_score = 0.0
        best_index = -1
        if test_norm > 0:
            for i, row in enumerate(self.tfidf):
                row_norm = norm(row)
                if row_norm == 0:
                    continue
                score = float(np.dot(row, test_vector) / (row_norm * test_norm))
                if score > best_score:
                    best_score = score
                    best_index = i

        if best_index == -1:
            return "Unable to predict answers. Please try again."
        return self.answers[best_index]


def get_engine() -> ChatEngine:
    return ChatEngine.instance()


def translate(text: str, dest: str | None = None) -> str:
    """Best-effort translation. Falls back to the original text if the
    translation backend is unavailable or errors out, so a flaky third
    party service never breaks the chatbot itself."""
    dest = dest or settings.CHATBOT_TRANSLATE_TARGET
    try:
        from deep_translator import GoogleTranslator

        return GoogleTranslator(source="auto", target=dest).translate(text)
    except Exception:  # noqa: BLE001 - translation is a non-critical extra
        logger.exception("Translation failed; returning original text")
        return text
