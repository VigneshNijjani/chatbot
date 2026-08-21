from unittest.mock import patch

from django.test import Client, TestCase
from django.urls import reverse

from .chatbot import ChatEngine, UNRECOGNIZED
from .models import Patient


class SignupLoginTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_signup_hashes_password_and_allows_login(self):
        response = self.client.post(
            reverse("SignupAction"),
            {
                "t1": "alice",
                "t2": "s3cret-pass",
                "t3": "1234567890",
                "t4": "alice@example.com",
                "t5": "123 Example St",
            },
        )
        self.assertEqual(response.status_code, 200)

        patient = Patient.objects.get(username="alice")
        self.assertNotEqual(patient.password_hash, "s3cret-pass")
        self.assertTrue(patient.check_password("s3cret-pass"))

        login_response = self.client.post(
            reverse("UserLoginAction"), {"t1": "alice", "t2": "s3cret-pass"}
        )
        self.assertContains(login_response, "welcome alice")

    def test_duplicate_signup_is_rejected(self):
        Patient.objects.create(username="bob", password_hash="x", contact="1", email="b@e.com", address="a")
        response = self.client.post(
            reverse("SignupAction"),
            {"t1": "bob", "t2": "pw", "t3": "1", "t4": "b@e.com", "t5": "addr"},
        )
        self.assertContains(response, "Username already exists")


class PageLoadTests(TestCase):
    def test_pages_load_without_errors(self):
        for name in ["index", "UserLogin", "Signup", "Chatbot", "TextChatbot"]:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200, f"{name} did not return 200")


class ChatEngineTests(TestCase):
    def test_handles_empty_input(self):
        engine = object.__new__(ChatEngine)
        self.assertEqual(engine.answer(""), UNRECOGNIZED)


class ChatDataViewTests(TestCase):
    @patch("ChatApp.views.translate", return_value="mocked-translation")
    @patch("ChatApp.views.get_engine")
    def test_chat_data_endpoint_returns_answer(self, mock_engine, mock_translate):
        mock_engine.return_value.answer.return_value = "Hello from the classifier."
        response = self.client.get(reverse("ChatData"), {"mytext": "hello"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("Chatbot:", response.content.decode())
        mock_translate.assert_called_once()


class IntentTrainingDataTests(TestCase):
    def test_preparation_has_all_intents_and_both_splits(self):
        try:
            import tensorflow  # noqa: F401
        except ImportError:
            self.skipTest("tensorflow is not installed in this environment")
        from django.conf import settings
        from ChatApp.lstm_model import prepare_training_data
        prep = prepare_training_data(settings.CHATBOT_DATASET_PATH)
        self.assertEqual(prep["num_intents"], 104)
        self.assertGreater(len(prep["train_inputs"]), 0)
        self.assertGreater(len(prep["validation_inputs"]), 0)
