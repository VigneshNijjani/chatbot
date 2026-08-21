import pickle

from django.conf import settings
from django.core.management.base import BaseCommand

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)

from ChatApp.lstm_model import (
    build_model,
    prepare_training_data,
)


class Command(BaseCommand):
    help = "Train the LSTM Seq2Seq medical chatbot."

    def add_arguments(self, parser):
        parser.add_argument(
            "--epochs",
            type=int,
            default=30,
            help="Number of training epochs",
        )

        parser.add_argument(
            "--batch-size",
            type=int,
            default=16,
            help="Training batch size",
        )

    def handle(self, *args, **options):

        model_dir = settings.CHATBOT_MODEL_DIR
        model_dir.mkdir(parents=True, exist_ok=True)

        self.stdout.write(
            self.style.WARNING(
                "\nPreparing LSTM training data..."
            )
        )

        prep = prepare_training_data(
            settings.CHATBOT_DATASET_PATH
        )

        model = build_model(
            prep["vocab_size"],
            prep["maxlen_questions"],
            prep["maxlen_answers"],
        )

        model.summary()

        self.stdout.write(
            self.style.WARNING(
                "\nSaving tokenizer and model configuration..."
            )
        )

        tokenizer_path = model_dir / "tokenizer.pkl"

        with open(tokenizer_path, "wb") as file:
            pickle.dump(prep["tokenizer"], file)

        config = {
            "vocab_size": prep["vocab_size"],
            "maxlen_questions": prep["maxlen_questions"],
            "maxlen_answers": prep["maxlen_answers"],
        }

        config_path = model_dir / "model_config.pkl"

        with open(config_path, "wb") as file:
            pickle.dump(config, file)

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
                verbose=1,
            ),

            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                verbose=1,
            ),

            ModelCheckpoint(
                filepath=str(
                    model_dir / "best_model.keras"
                ),
                monitor="val_loss",
                save_best_only=True,
                verbose=1,
            ),
        ]

        self.stdout.write(
            self.style.SUCCESS(
                "\nStarting LSTM training...\n"
            )
        )

        history = model.fit(
            [
                prep["encoder_input_data"],
                prep["decoder_input_data"],
            ],
            prep["decoder_target_data"],
            epochs=options["epochs"],
            batch_size=options["batch_size"],
            validation_split=0.2,
            shuffle=True,
            callbacks=callbacks,
            verbose=1,
        )

        # Save final model
        model.save(
            str(model_dir / "model.keras")
        )

        # Save training history
        history_path = model_dir / "lstm_history.pckl"

        with open(history_path, "wb") as file:
            pickle.dump(
                history.history,
                file,
            )

        self.stdout.write(
            self.style.SUCCESS(
                "\n====================================="
            )
        )

        self.stdout.write(
            self.style.SUCCESS(
                "LSTM Training Completed Successfully!"
            )
        )

        self.stdout.write(
            self.style.SUCCESS(
                f"Training Accuracy: "
                f"{history.history['accuracy'][-1]:.4f}"
            )
        )

        self.stdout.write(
            self.style.SUCCESS(
                f"Validation Accuracy: "
                f"{history.history['val_accuracy'][-1]:.4f}"
            )
        )

        self.stdout.write(
            self.style.SUCCESS(
                f"Best model: {model_dir / 'best_model.keras'}"
            )
        )

        self.stdout.write(
            self.style.SUCCESS(
                "=====================================\n"
            )
        )