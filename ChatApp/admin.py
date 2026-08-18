from django.contrib import admin

from .models import ChatHistory, Patient


@admin.register(Patient)
class PatientAdmin(admin.ModelAdmin):
    list_display = ("username", "email", "contact", "created_at")
    search_fields = ("username", "email")


@admin.register(ChatHistory)
class ChatHistoryAdmin(admin.ModelAdmin):
    list_display = ("username", "question", "chat_date")
    list_filter = ("chat_date",)
    search_fields = ("username", "question")
