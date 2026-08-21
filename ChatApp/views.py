import os
import shutil
import subprocess
import tempfile
from datetime import date

from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.http import HttpResponse
from django.shortcuts import render
from django.utils.html import escape
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from .chatbot import UNRECOGNIZED, get_engine, translate
from .models import ChatHistory, Patient


def index(request):
    return render(request, "index.html", {})


def UserLogin(request):
    return render(request, "UserLogin.html", {})


@require_POST
def UserLoginAction(request):
    username = request.POST.get("t1", "")
    password = request.POST.get("t2", "")

    patient = Patient.objects.filter(username=username).first()
    if patient and patient.check_password(password):
        request.session["username"] = patient.username
        context = {"data": f"welcome {patient.username}"}
        return render(request, "UserScreen.html", context)

    context = {"data": "login failed"}
    return render(request, "UserLogin.html", context)


def Signup(request):
    return render(request, "Signup.html", {})


@require_POST
def SignupAction(request):
    username = request.POST.get("t1", "").strip()
    password = request.POST.get("t2", "")
    contact = request.POST.get("t3", "").strip()
    email = request.POST.get("t4", "").strip()
    address = request.POST.get("t5", "").strip()

    status = None
    if not all([username, password, contact, email, address]):
        status = "All fields are required"
    elif Patient.objects.filter(username=username).exists():
        status = "Username already exists"

    if status is None:
        patient = Patient(username=username, contact=contact, email=email, address=address)
        patient.set_password(password)
        patient.save()
        status = "Signup Process Completed. You can Login now"

    return render(request, "Signup.html", {"data": status})


def _require_login(request):
    """Returns the logged-in username from the session, or None."""
    return request.session.get("username")


def TrainModel(request):
    history_path = settings.CHATBOT_HISTORY_PATH
    if not history_path.exists():
        context = {
            "data": (
                "No training history found yet. Run `python manage.py "
                "train_chatbot` first to train the intent classifier."
            )
        }
        return render(request, "UserScreen.html", context)

    import pickle
    import base64
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(history_path, "rb") as fh:
        data = pickle.load(fh)

    accuracy_value = data.get("accuracy", data.get("acc", []))
    loss_value = data.get("loss", [])

    val_accuracy_value = data.get("val_accuracy", [])
    val_loss_value = data.get("val_loss", [])

    accuracy = accuracy_value[-1] if accuracy_value else 0

    plt.figure(figsize=(10, 6))

    epochs = range(1, len(accuracy_value) + 1)

    # Accuracy
    plt.plot(
        epochs,
        accuracy_value,
        marker="o",
        linestyle="-",
        label="Training Accuracy"
    )

    if val_accuracy_value:
        plt.plot(
            epochs,
            val_accuracy_value,
            marker="o",
            linestyle="-",
            label="Validation Accuracy"
        )

    # Loss
    plt.plot(
        epochs,
        loss_value,
        marker="o",
        linestyle="--",
        label="Training Loss"
    )

    if val_loss_value:
        plt.plot(
            epochs,
            val_loss_value,
            marker="o",
            linestyle="--",
            label="Validation Loss"
        )

    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Intent Classifier Training Accuracy & Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close()

    img_b64 = base64.b64encode(buf.getvalue()).decode()

    context = {
        "data": f"Intent Classifier Training Accuracy: {accuracy:.4f}",
        "img": img_b64
    }

    return render(request, "UserScreen.html", context)


def TextChatbot(request):
    return render(request, "TextChatbot.html", {})


def Chatbot(request):
    return render(request, "Chatbot.html", {})


def _save_history(username, text, output):
    if not username:
        return
    ChatHistory.objects.create(
        username=username, question=text[:300], answer=output[:2300], chat_date=date.today()
    )


@require_GET
def ChatData(request):
    question = request.GET.get("mytext", "")
    output = get_engine().answer(question)
    _save_history(_require_login(request), question, output)
    translated = translate(output)
    return HttpResponse(f"Chatbot: {output}\n{translated}", content_type="text/plain")


@csrf_exempt
@require_POST
def record(request):
    audio_data = request.FILES.get("data")
    if audio_data is None:
        return HttpResponse("No audio received", status=400, content_type="text/plain")

    ffmpeg_bin = shutil.which("ffmpeg")
    output_text = UNRECOGNIZED
    recognized_text = UNRECOGNIZED

    with tempfile.TemporaryDirectory() as tmp_dir:
        fs = FileSystemStorage(location=tmp_dir)
        raw_name = fs.save("record.webm", audio_data)
        raw_path = os.path.join(tmp_dir, raw_name)
        wav_path = os.path.join(tmp_dir, "record.wav")

        if ffmpeg_bin:
            try:
                subprocess.run(
                    [ffmpeg_bin, "-y", "-i", raw_path, wav_path],
                    check=True,
                    capture_output=True,
                )
            except subprocess.CalledProcessError:
                wav_path = None
        else:
            wav_path = None

        if wav_path and os.path.exists(wav_path):
            import speech_recognition as sr

            recognizer = sr.Recognizer()
            try:
                with sr.AudioFile(wav_path) as source:
                    audio = recognizer.record(source)
                recognized_text = recognizer.recognize_google(audio)
            except Exception:
                recognized_text = UNRECOGNIZED

    if recognized_text != UNRECOGNIZED:
        output_text = get_engine().answer(recognized_text)
        _save_history(_require_login(request), recognized_text, output_text)
    else:
        output_text = "Unable to recognize. Please try again"

    translated = translate(output_text)
    return HttpResponse(f"Chatbot: {output_text}\n{translated}", content_type="text/plain")


def ViewHistory(request):
    username = _require_login(request)
    rows = ChatHistory.objects.filter(username=username).order_by("-chat_date") if username else []

    parts = [
        '<table border=1 align=center width=100%>'
        "<tr><th>Username</th><th>Question</th><th>Chatbot Response</th><th>Date</th></tr>"
    ]
    for row in rows:
        parts.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                escape(row.username), escape(row.question), escape(row.answer), row.chat_date
            )
        )
    parts.append("</table>")

    context = {"data": "".join(parts)}
    return render(request, "UserScreen.html", context)
