from __future__ import annotations

import logging
import pickle
import threading

import numpy as np

from django.conf import settings
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from .lstm_model import START_TOKEN, END_TOKEN


logger = logging.getLogger(__name__)

UNRECOGNIZED = "unable to recognize"


class ChatEngine:
    """
    LSTM Seq2Seq chatbot engine.

    The model is loaded lazily on the first request
    and reused by the Django process.
    """

    _instance = None
    _lock = threading.Lock()

    def __init__(self):

        # =====================================================
        # PATHS
        # =====================================================

        model_path = (
            settings.CHATBOT_MODEL_DIR
            / "best_model.keras"
        )

        tokenizer_path = (
            settings.CHATBOT_MODEL_DIR
            / "tokenizer.pkl"
        )

        config_path = (
            settings.CHATBOT_MODEL_DIR
            / "model_config.pkl"
        )

        # =====================================================
        # CHECK FILES
        # =====================================================

        if not model_path.exists():
            raise FileNotFoundError(
                f"LSTM model not found: {model_path}. "
                "Run `python manage.py train_chatbot` first."
            )

        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Tokenizer not found: {tokenizer_path}. "
                "Run `python manage.py train_chatbot` first."
            )

        if not config_path.exists():
            raise FileNotFoundError(
                f"Model configuration not found: {config_path}. "
                "Run `python manage.py train_chatbot` first."
            )

        # =====================================================
        # LOAD MODEL
        # =====================================================

        logger.info("Loading LSTM chatbot model...")

        self.model = load_model(
            str(model_path),
            compile=False,
        )

        # =====================================================
        # LOAD TOKENIZER
        # =====================================================

        with open(tokenizer_path, "rb") as file:
            self.tokenizer = pickle.load(file)

        # =====================================================
        # LOAD CONFIG
        # =====================================================

        with open(config_path, "rb") as file:
            self.config = pickle.load(file)

        self.maxlen_questions = self.config[
            "maxlen_questions"
        ]

        self.maxlen_answers = self.config[
            "maxlen_answers"
        ]

        # =====================================================
        # GET SPECIAL TOKEN IDS
        # =====================================================

        self.start_token_id = (
            self.tokenizer.word_index.get(
                START_TOKEN
            )
        )

        self.end_token_id = (
            self.tokenizer.word_index.get(
                END_TOKEN
            )
        )

        # =====================================================
        # VALIDATE SPECIAL TOKENS
        # =====================================================

        if self.start_token_id is None:
            raise RuntimeError(
                f"START token `{START_TOKEN}` "
                "was not found in tokenizer."
            )

        if self.end_token_id is None:
            raise RuntimeError(
                f"END token `{END_TOKEN}` "
                "was not found in tokenizer."
            )

        logger.info(
            "START token ID: %s",
            self.start_token_id,
        )

        logger.info(
            "END token ID: %s",
            self.end_token_id,
        )

        logger.info(
            "LSTM chatbot model loaded successfully."
        )

    # =========================================================
    # SINGLETON
    # =========================================================

    @classmethod
    def instance(cls):

        if cls._instance is None:

            with cls._lock:

                if cls._instance is None:
                    cls._instance = cls()

        return cls._instance

    # =========================================================
    # ANSWER
    # =========================================================

    def answer(self, text: str) -> str:

        if not text or not text.strip():
            return UNRECOGNIZED

        question = text.strip().lower()

        # =====================================================
        # ENCODE USER QUESTION
        # =====================================================

        sequence = (
            self.tokenizer.texts_to_sequences(
                [question]
            )
        )

        # If no known words are found
        if not sequence or not sequence[0]:

            return (
                "I couldn't understand that question. "
                "Please try asking it differently."
            )

        encoder_input = pad_sequences(
            sequence,
            maxlen=self.maxlen_questions,
            padding="post",
        )

        # =====================================================
        # DECODER STARTS WITH <start>
        # =====================================================

        decoder_sequence = [
            self.start_token_id
        ]

        generated_words = []

        # =====================================================
        # GENERATE RESPONSE
        # =====================================================

        for _ in range(
            self.maxlen_answers - 1
        ):

            decoder_input = pad_sequences(
                [decoder_sequence],
                maxlen=self.maxlen_answers - 1,
                padding="post",
            )

            predictions = self.model.predict(
                [
                    encoder_input,
                    decoder_input,
                ],
                verbose=0,
            )

            # Position corresponding to the
            # newest decoder token
            current_position = (
                len(decoder_sequence) - 1
            )

            probabilities = predictions[
                0,
                current_position,
            ]

            next_token_id = int(
                np.argmax(probabilities)
            )

            # =================================================
            # STOP CONDITIONS
            # =================================================

            if (
                next_token_id
                == self.end_token_id
            ):
                break

            if next_token_id == 0:
                break

            # =================================================
            # TOKEN ID → WORD
            # =================================================

            word = self.tokenizer.index_word.get(
                next_token_id
            )

            if word is None:
                break

            if word in (
                START_TOKEN,
                END_TOKEN,
            ):
                break

            generated_words.append(word)

            decoder_sequence.append(
                next_token_id
            )

        # =====================================================
        # NO RESPONSE
        # =====================================================

        if not generated_words:

            return (
                "Unable to generate an answer. "
                "Please try asking the question differently."
            )

        # =====================================================
        # FINAL RESPONSE
        # =====================================================

        return " ".join(generated_words)


# =============================================================
# ENGINE ACCESS
# =============================================================

def get_engine():
    return ChatEngine.instance()


# =============================================================
# TRANSLATION
# =============================================================

def translate(
    text: str,
    dest: str | None = None,
) -> str:

    """
    Best-effort translation.

    If translation fails, the original English
    response is returned.
    """

    dest = (
        dest
        or settings.CHATBOT_TRANSLATE_TARGET
    )

    try:

        from deep_translator import (
            GoogleTranslator
        )

        return GoogleTranslator(
            source="auto",
            target=dest,
        ).translate(text)

    except Exception:

        logger.exception(
            "Translation failed; "
            "returning original text"
        )

        return text