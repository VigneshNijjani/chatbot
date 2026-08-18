"""
Offline training for the (optional) LSTM seq2seq model.

Usage:
    python manage.py train_chatbot
    python manage.py train_chatbot --epochs 200 --batch-size 32
"""

import pickle

from django.conf import settings
from django.core.management.base import BaseCommand

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)

from ChatApp.lstm_model import build_model, prepare_training_data


class Command(BaseCommand):
    help = "Train the LSTM seq2seq chatbot."

    def add_arguments(self, parser):
        parser.add_argument(
            "--epochs",
            type=int,
            default=200,
            help="Number of training epochs",
        )

        parser.add_argument(
            "--batch-size",
            type=int,
            default=32,
            help="Training batch size",
        )

    def handle(self, *args, **options):

        model_dir = settings.CHATBOT_MODEL_DIR
        model_dir.mkdir(parents=True, exist_ok=True)

        prep = prepare_training_data(settings.CHATBOT_DATASET_PATH)

        model = build_model(
            prep["vocab_size"],
            prep["maxlen_questions"],
            prep["maxlen_answers"],
        )

        callbacks = [

            EarlyStopping(
                monitor="val_loss",
                patience=20,
                restore_best_weights=True,
                verbose=1,
            ),

            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1,
            ),

            ModelCheckpoint(
                filepath=str(model_dir / "best_model.keras"),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),

        ]

        history = model.fit(

    [
        prep["encoder_input_data"],
        prep["decoder_input_data"],
    ],

    prep["decoder_output_data"],

    epochs=options.get("epochs", 300),

    batch_size=options.get("batch_size", 32),

    validation_split=0.2,

    shuffle=True,

    callbacks=callbacks,

    verbose=1,

)

        model.save(str(model_dir / "model.keras"))

        with open(str(model_dir / "lstm_history.pckl"), "wb") as f:
            pickle.dump(history.history, f)

        self.stdout.write(
            self.style.SUCCESS(
                "\n====================================="
            )
        )

        self.stdout.write(
            self.style.SUCCESS(
                "Training Completed Successfully!"
            )
        )

        self.stdout.write(
            self.style.SUCCESS(
                f"Training Accuracy : {history.history['accuracy'][-1]:.4f}"
            )
        )

        self.stdout.write(
            self.style.SUCCESS(
                f"Validation Accuracy : {history.history['val_accuracy'][-1]:.4f}"
            )
        )

        self.stdout.write(
            self.style.SUCCESS(
                "====================================="
            )
        )