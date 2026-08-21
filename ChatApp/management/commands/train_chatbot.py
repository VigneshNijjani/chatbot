"""Train the offline LSTM intent classifier used by ChatEngine."""
import pickle

from django.conf import settings
from django.core.management.base import BaseCommand
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from ChatApp.lstm_model import build_model, prepare_training_data


class Command(BaseCommand):
    help = "Train the LSTM medical intent classifier."

    def add_arguments(self, parser):
        parser.add_argument("--epochs", type=int, default=20, help="Maximum number of training epochs")
        parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")

    def handle(self, *args, **options):
        model_dir = settings.CHATBOT_MODEL_DIR
        model_dir.mkdir(parents=True, exist_ok=True)
        prep = prepare_training_data(settings.CHATBOT_DATASET_PATH)
        model = build_model(prep["vocab_size"], prep["maxlen_questions"], prep["num_intents"])
        model.summary(print_fn=self.stdout.write)
        with open(settings.CHATBOT_INTENT_TOKENIZER_PATH, "wb") as file:
            pickle.dump(prep["tokenizer"], file)
        config = {"vocab_size": prep["vocab_size"], "maxlen_questions": prep["maxlen_questions"], "intent_names": prep["intent_names"], "confidence_threshold": 0.35}
        with open(settings.CHATBOT_INTENT_CONFIG_PATH, "wb") as file:
            pickle.dump(config, file)
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
            ModelCheckpoint(str(settings.CHATBOT_INTENT_MODEL_PATH), monitor="val_loss", save_best_only=True, verbose=1),
        ]
        history = model.fit(prep["train_inputs"], prep["train_labels"], validation_data=(prep["validation_inputs"], prep["validation_labels"]), epochs=options["epochs"], batch_size=options["batch_size"], shuffle=True, callbacks=callbacks, verbose=1)
        model.save(str(settings.CHATBOT_INTENT_FINAL_MODEL_PATH))
        with open(settings.CHATBOT_HISTORY_PATH, "wb") as file:
            pickle.dump(history.history, file)
        self.stdout.write(self.style.SUCCESS("\nIntent-classifier training completed."))
        self.stdout.write(self.style.SUCCESS(f"Training accuracy: {history.history['accuracy'][-1]:.4f}"))
        self.stdout.write(self.style.SUCCESS(f"Validation accuracy: {history.history['val_accuracy'][-1]:.4f}"))
        self.stdout.write(self.style.SUCCESS(f"Best model: {settings.CHATBOT_INTENT_MODEL_PATH}"))
