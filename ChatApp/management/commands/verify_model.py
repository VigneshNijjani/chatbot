"""
Verifies that the shipped model/model.h5 loads correctly under the modern
tensorflow.keras stack, and that it can run a forward pass (prediction)
without errors.

Usage:
    python manage.py verify_model
"""

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from ChatApp.lstm_model import load_pretrained


class Command(BaseCommand):
    help = "Verify model/model.h5 loads and can run a prediction under the current TensorFlow version."

    def handle(self, *args, **options):
        model_path = settings.CHATBOT_MODEL_PATH
        if not model_path.exists():
            raise CommandError(f"No model found at {model_path}")

        self.stdout.write(f"Loading {model_path} ...")
        model, prep = load_pretrained(settings.CHATBOT_DATASET_PATH, model_path)
        self.stdout.write(self.style.SUCCESS("Model loaded and weights matched successfully."))

        sample_encoder = prep["encoder_input_data"][:1]
        sample_decoder = prep["decoder_input_data"][:1]
        prediction = model.predict([sample_encoder, sample_decoder], verbose=0)

        self.stdout.write(f"Prediction output shape: {prediction.shape}")
        expected_shape = (1, prep["maxlen_answers"], prep["vocab_size"])
        if prediction.shape != expected_shape:
            raise CommandError(
                f"Unexpected prediction shape {prediction.shape}, expected {expected_shape}"
            )

        self.stdout.write(self.style.SUCCESS("Prediction executed correctly."))
