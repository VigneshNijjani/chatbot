"""Data preparation and model construction for the medical intent classifier."""
from __future__ import annotations

import json
import random

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, preprocessing

UNK_TOKEN = "<unk>"
SPLIT_SEED = 20260821


def load_intents(dataset_path):
    """Load every pattern once with its intent label and collect responses."""
    with open(dataset_path, encoding="utf-8") as fh:
        intents = json.load(fh)["intents"]
    questions, labels, responses_by_intent = [], [], {}
    for intent in intents:
        tag = str(intent.get("tag", "")).strip()
        patterns = intent.get("patterns", [])
        responses = [str(item).strip() for item in intent.get("responses", []) if str(item).strip()]
        if not tag or not patterns or not responses:
            raise ValueError(f"Intent {tag!r} must have a tag, patterns, and responses.")
        responses_by_intent[tag] = responses
        for pattern in patterns:
            text = str(pattern).strip().lower()
            if text:
                questions.append(text)
                labels.append(tag)
    if not questions:
        raise ValueError("Dataset contains no usable question patterns.")
    return questions, labels, responses_by_intent


def create_tokenizer(questions):
    tokenizer = preprocessing.text.Tokenizer(
        oov_token=UNK_TOKEN,
        filters='!"#$%&()*+,-./:;=?@[\\]^_`{|}~\t\n',
    )
    tokenizer.fit_on_texts(questions)
    return tokenizer


def _stratified_split(label_ids, validation_fraction=0.2):
    """Deterministically keep every intent in both training and validation."""
    groups = {}
    for index, label in enumerate(label_ids):
        groups.setdefault(int(label), []).append(index)
    rng = random.Random(SPLIT_SEED)
    train_indices, validation_indices = [], []
    for indices in groups.values():
        rng.shuffle(indices)
        validation_count = max(1, round(len(indices) * validation_fraction))
        validation_indices.extend(indices[:validation_count])
        train_indices.extend(indices[validation_count:])
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return np.array(train_indices), np.array(validation_indices)


def prepare_training_data(dataset_path):
    questions, labels, responses_by_intent = load_intents(dataset_path)
    intent_names = list(responses_by_intent)
    intent_to_id = {tag: index for index, tag in enumerate(intent_names)}
    label_ids = np.array([intent_to_id[label] for label in labels], dtype="int32")
    tokenizer = create_tokenizer(questions)
    sequences = tokenizer.texts_to_sequences(questions)
    maxlen_questions = max(len(sequence) for sequence in sequences)
    inputs = preprocessing.sequence.pad_sequences(sequences, maxlen=maxlen_questions, padding="post")
    train_indices, validation_indices = _stratified_split(label_ids)
    return {
        "tokenizer": tokenizer, "vocab_size": len(tokenizer.word_index) + 1,
        "maxlen_questions": maxlen_questions, "intent_names": intent_names,
        "num_intents": len(intent_names), "train_inputs": np.array(inputs[train_indices]),
        "train_labels": label_ids[train_indices], "validation_inputs": np.array(inputs[validation_indices]),
        "validation_labels": label_ids[validation_indices],
    }


def build_model(vocab_size, maxlen_questions, num_intents):
    """Compact BiLSTM classifier: question -> intent, never question -> text."""
    inputs = layers.Input(shape=(maxlen_questions,), name="question_tokens")
    x = layers.Embedding(vocab_size, 128, mask_zero=True, name="embedding")(inputs)
    x = layers.Bidirectional(layers.LSTM(96, dropout=0.25), name="question_encoder")(x)
    x = layers.Dropout(0.35, name="classifier_dropout")(x)
    x = layers.Dense(128, activation="relu", name="classifier_dense")(x)
    x = layers.Dropout(0.25, name="classifier_dense_dropout")(x)
    outputs = layers.Dense(num_intents, activation="softmax", name="intent_output")(x)
    model = models.Model(inputs, outputs, name="medical_intent_classifier")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0), loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
    return model
