

from __future__ import annotations
import tensorflow as tf

import json


def load_intents(dataset_path):
    with open(dataset_path, encoding="utf-8") as fh:
        data = json.load(fh)["intents"]

    questions = []
    answers = []

    for intent in data:
        for pattern in intent["patterns"]:
            for response in intent["responses"]:
                questions.append(pattern.strip().lower())
                answers.append(response.strip())

    return questions, answers


def prepare_training_data(dataset_path):
    import numpy as np
    from tensorflow.keras import preprocessing
    from tensorflow.keras.utils import to_categorical

    questions, answers = load_intents(dataset_path)

    tokenizer = preprocessing.text.Tokenizer(
    oov_token="<UNK>",
    filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
)
    tokenizer.fit_on_texts(questions + answers)

    vocab_size = len(tokenizer.word_index) + 1

    tokenized_questions = tokenizer.texts_to_sequences(questions)
    maxlen_questions = max(len(x) for x in tokenized_questions)

    encoder_input_data = np.array(
        preprocessing.sequence.pad_sequences(
            tokenized_questions,
            maxlen=maxlen_questions,
            padding="post",
        )
    )

    tokenized_answers = tokenizer.texts_to_sequences(answers)
    maxlen_answers = max(len(x) for x in tokenized_answers)

    decoder_input_data = np.array(
        preprocessing.sequence.pad_sequences(
            tokenized_answers,
            maxlen=maxlen_answers,
            padding="post",
        )
    )

    decoder_target = []

    for seq in tokenized_answers:
        decoder_target.append(seq[1:])

    decoder_target = preprocessing.sequence.pad_sequences(
        decoder_target,
        maxlen=maxlen_answers,
        padding="post",
    )

    decoder_output_data = np.array(
        to_categorical(decoder_target, num_classes=vocab_size)
    )

    return {
        "tokenizer": tokenizer,
        "vocab_size": vocab_size,
        "maxlen_questions": maxlen_questions,
        "maxlen_answers": maxlen_answers,
        "encoder_input_data": encoder_input_data,
        "decoder_input_data": decoder_input_data,
        "decoder_output_data": decoder_output_data,
    }


def build_model(vocab_size, maxlen_questions, maxlen_answers):
    from tensorflow.keras import layers, models, optimizers

    EMBEDDING_DIM = 512
    LSTM_UNITS = 512

    # ---------------- Encoder ----------------

    encoder_inputs = layers.Input(shape=(maxlen_questions,))

    encoder_embedding = layers.Embedding(
        input_dim=vocab_size,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
        embeddings_initializer="he_uniform",
    )(encoder_inputs)

    encoder = layers.Bidirectional(
    layers.LSTM(
        LSTM_UNITS // 2,
        return_state=True,
        dropout=0.4,
        recurrent_dropout=0.4,
    )
)

    _, fh, fc, bh, bc = encoder(encoder_embedding)

    state_h = layers.Concatenate()([fh, bh])
    state_c = layers.Concatenate()([fc, bc])

    encoder_states = [state_h, state_c]

    # ---------------- Decoder ----------------

    decoder_inputs = layers.Input(shape=(maxlen_answers,))

    decoder_embedding = layers.Embedding(
        input_dim=vocab_size,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
        embeddings_initializer="he_uniform",
    )(decoder_inputs)

    decoder_lstm = layers.LSTM(
        LSTM_UNITS,
        return_sequences=True,
        return_state=True,
        dropout=0.4,
        recurrent_dropout=0.4,
    )

    decoder_outputs, _, _ = decoder_lstm(
    decoder_embedding,
    initial_state=encoder_states,
)

    decoder_outputs = layers.LayerNormalization()(decoder_outputs)

    decoder_outputs = layers.Dense(
    512,
    activation="relu"
)(decoder_outputs)

    decoder_outputs = layers.Dropout(0.4)(decoder_outputs)

    outputs = layers.Dense(vocab_size,activation="softmax")(decoder_outputs)

    model = models.Model(
        [encoder_inputs, decoder_inputs],
        outputs,
    )

    optimizer = optimizers.Adam(
        learning_rate=0.001,
        clipnorm=1.0,
    )

    model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=0.1
    ),
    metrics=["accuracy"],
)

    return model


def load_pretrained(dataset_path, model_path):
    prep = prepare_training_data(dataset_path)

    model = build_model(
        prep["vocab_size"],
        prep["maxlen_questions"],
        prep["maxlen_answers"],
    )

    model.load_weights(str(model_path))

    return model, prep