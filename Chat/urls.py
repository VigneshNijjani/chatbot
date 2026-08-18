from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import path

from ChatApp import views

urlpatterns = [
    path("admin/", admin.site.urls),

    # Home
    path("", views.index, name="index"),

    path("UserLogin", views.UserLogin, name="UserLogin"),
    path("UserLoginAction", views.UserLoginAction, name="UserLoginAction"),
    path("Signup.html", views.Signup, name="Signup"),
    path("SignupAction", views.SignupAction, name="SignupAction"),
    path("TrainModel", views.TrainModel, name="TrainModel"),
    path("ViewHistory", views.ViewHistory, name="ViewHistory"),
    path("Chatbot", views.Chatbot, name="Chatbot"),
    path("record", views.record, name="record"),
    path("TextChatbot", views.TextChatbot, name="TextChatbot"),
    path("ChatData", views.ChatData, name="ChatData"),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)