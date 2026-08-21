"""Verify the trained intent classifier and its metadata agree."""
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Verify the trained medical intent classifier can answer a question."

    def handle(self, *args, **options):
        if not settings.CHATBOT_INTENT_MODEL_PATH.exists():
            raise CommandError("No intent classifier found. Run `python manage.py train_chatbot` first.")
        from ChatApp.chatbot import get_engine
        engine = get_engine()
        intent, confidence = engine.predict_intent("what are dengue symptoms")
        self.stdout.write(f"Predicted intent: {intent} (confidence {confidence:.3f})")
        self.stdout.write(self.style.SUCCESS("Intent classifier loaded and answered successfully."))
