from django.db import models
from django.contrib.auth.hashers import make_password, check_password


class Patient(models.Model):
    """
    Replaces the old raw-SQL `register` table (see DB.txt, now superseded by
    migrations). Passwords are stored using Django's password hashers
    instead of plain text.
    """

    username = models.CharField(max_length=50, unique=True)
    password_hash = models.CharField(max_length=255)
    contact = models.CharField(max_length=12)
    email = models.EmailField(max_length=254)
    address = models.CharField(max_length=200)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "patient"

    def __str__(self):
        return self.username

    def set_password(self, raw_password):
        self.password_hash = make_password(raw_password)

    def check_password(self, raw_password):
        return check_password(raw_password, self.password_hash)


class ChatHistory(models.Model):
    """Replaces the old raw-SQL `history` table."""

    username = models.CharField(max_length=50)
    question = models.CharField(max_length=300)
    answer = models.CharField(max_length=2300)
    chat_date = models.DateField()

    class Meta:
        db_table = "chat_history"
        verbose_name_plural = "Chat history"

    def __str__(self):
        return f"{self.username}: {self.question[:40]}"
