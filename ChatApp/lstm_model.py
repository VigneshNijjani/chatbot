from __future__ import annotations

import json
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, preprocessing


START_TOKEN = "<start>"
END_TOKEN = "<end>"
UNK_TOKEN = "<unk>"


# ============================================================
# LOAD DATASET
# ============================================================

def load_intents(dataset_path):
    with open(dataset_path, encoding="utf-8") as fh:
        data = json.load(fh)["intents"]

    questions = []
    answers = []

    for intent in data:
        patterns = intent.get("patterns", [])
        responses = intent.get("responses", [])

        

    for pattern in patterns:
        response = random.choice(responses)

        questions.append(pattern.strip().lower())
        answers.append(
            f"{START_TOKEN} {response.strip().lower()} {END_TOKEN}"
        )

    return questions, answers


# ============================================================
# TOKENIZER
# ============================================================

def create_tokenizer(questions, answers):
    tokenizer = preprocessing.text.Tokenizer(
        oov_token=UNK_TOKEN,
        filters='!"#$%&()*+,-./:;=?@[\\]^_`{|}~\t\n',
    )

    tokenizer.fit_on_texts(questions + answers)

    return tokenizer


# ============================================================
# PREPARE TRAINING DATA
# ============================================================

def prepare_training_data(dataset_path):
    questions, answers = load_intents(dataset_path)

    tokenizer = create_tokenizer(
        questions,
        answers,
    )

    vocab_size = len(tokenizer.word_index) + 1

    question_sequences = tokenizer.texts_to_sequences(
        questions
    )

    answer_sequences = tokenizer.texts_to_sequences(
        answers
    )

    maxlen_questions = max(
        len(sequence)
        for sequence in question_sequences
    )

    maxlen_answers = max(
        len(sequence)
        for sequence in answer_sequences
    )

    encoder_input_data = preprocessing.sequence.pad_sequences(
        question_sequences,
        maxlen=maxlen_questions,
        padding="post",
    )

    full_answer_data = preprocessing.sequence.pad_sequences(
        answer_sequences,
        maxlen=maxlen_answers,
        padding="post",
    )

    # ---------------------------------------------------------

    decoder_input_data = full_answer_data[:, :-1]

    decoder_target_data = full_answer_data[:, 1:]

    return {
        "tokenizer": tokenizer,

        "vocab_size": vocab_size,

        "maxlen_questions": maxlen_questions,

        "maxlen_answers": maxlen_answers,

        "encoder_input_data": np.array(
            encoder_input_data
        ),

        "decoder_input_data": np.array(
            decoder_input_data
        ),

        "decoder_target_data": np.array(
            decoder_target_data
        ),
    }


# ============================================================
# BUILD MODEL
# ============================================================

def build_model(
    vocab_size,
    maxlen_questions,
    maxlen_answers,
):

    # ---------------------------------------------------------
    # Model parameters
    # ---------------------------------------------------------

    EMBEDDING_DIM = 128
    LSTM_UNITS = 128

    # ---------------------------------------------------------
    # Encoder
    # ---------------------------------------------------------

    encoder_inputs = layers.Input(
        shape=(maxlen_questions,),
        name="encoder_inputs",
    )

    encoder_embedding = layers.Embedding(
        input_dim=vocab_size,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
        name="encoder_embedding",
    )(encoder_inputs)

    encoder_lstm = layers.Bidirectional(
        layers.LSTM(
            LSTM_UNITS // 2,
            return_state=True,

            dropout=0.3,

            recurrent_dropout=0.1,
        ),
        name="encoder_lstm",
    )

    (
        _,
        forward_h,
        forward_c,
        backward_h,
        backward_c,
    ) = encoder_lstm(
        encoder_embedding
    )

    state_h = layers.Concatenate(
        name="encoder_state_h"
    )(
        [
            forward_h,
            backward_h,
        ]
    )

    state_c = layers.Concatenate(
        name="encoder_state_c"
    )(
        [
            forward_c,
            backward_c,
        ]
    )

    encoder_states = [
        state_h,
        state_c,
    ]

    # ---------------------------------------------------------
    # Decoder
    # ---------------------------------------------------------

    decoder_inputs = layers.Input(
        shape=(maxlen_answers - 1,),
        name="decoder_inputs",
    )

    decoder_embedding_layer = layers.Embedding(
        input_dim=vocab_size,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
        name="decoder_embedding",
    )

    decoder_embedding = decoder_embedding_layer(
        decoder_inputs
    )

    decoder_lstm = layers.LSTM(
        LSTM_UNITS,
        return_sequences=True,
        return_state=True,

        dropout=0.3,

        recurrent_dropout=0.1,

        name="decoder_lstm",
    )

    (
        decoder_outputs,
        _,
        _,
    ) = decoder_lstm(
        decoder_embedding,
        initial_state=encoder_states,
    )

    # ---------------------------------------------------------
    # Layer normalization
    # ---------------------------------------------------------

    decoder_outputs = layers.LayerNormalization(
        name="decoder_layer_normalization"
    )(decoder_outputs)

    # ---------------------------------------------------------
    # Dense layer
    # ---------------------------------------------------------

    decoder_outputs = layers.Dense(
        128,
        activation="relu",
        name="decoder_dense",
    )(decoder_outputs)

    # ---------------------------------------------------------
    # Dropout
    # ---------------------------------------------------------

    decoder_outputs = layers.Dropout(
        0.3,
        name="decoder_dropout",
    )(decoder_outputs)

    # ---------------------------------------------------------
    # Output
    # ---------------------------------------------------------

    outputs = layers.Dense(
        vocab_size,
        activation="softmax",
        name="output",
    )(decoder_outputs)

    # ---------------------------------------------------------
    # Create model
    # ---------------------------------------------------------

    model = models.Model(
        [
            encoder_inputs,
            decoder_inputs,
        ],
        outputs,
        name="medical_lstm_seq2seq",
    )

    # ---------------------------------------------------------
    # Compile
    # ---------------------------------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0005,
            clipnorm=1.0,
        ),

        loss=tf.keras.losses.SparseCategoricalCrossentropy(),

        metrics=[
            "accuracy"
        ],
    )

    return model


# ============================================================
# TRAINING CALLBACKS
# ============================================================

def get_training_callbacks(
    checkpoint_path="model/best_model.keras",
):

    # ---------------------------------------------------------
    # Early stopping
    # ---------------------------------------------------------

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",

    
        patience=2,

       
        restore_best_weights=True,

        verbose=1,
    )

    # ---------------------------------------------------------
    # Reduce learning rate
    # ---------------------------------------------------------

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",

        factor=0.5,

        patience=1,

        min_lr=1e-6,

        verbose=1,
    )

    # ---------------------------------------------------------
    # Save best model
    # ---------------------------------------------------------

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path,

        monitor="val_loss",

      
        save_best_only=True,

       
        save_weights_only=False,

        verbose=1,
    )

    return [
        early_stopping,
        reduce_lr,
        checkpoint,
    ]