FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DJANGO_SETTINGS_MODULE=Chat.settings

WORKDIR /app

# System dependencies:
# - ffmpeg: audio conversion for the voice chatbot
# - libsndfile1: runtime dependency for audio handling
# (PyMySQL is pure Python and the pinned numpy/pandas/scikit-learn/
# tensorflow-cpu versions all ship manylinux wheels, so no C build
# toolchain is required here.)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# collectstatic only needs a SECRET_KEY to satisfy settings.py at import
# time; it does not touch the database, so a throwaway build-time value is
# fine here (the real DJANGO_SECRET_KEY is provided at runtime).
RUN DJANGO_SECRET_KEY=build-time-placeholder-key \
    python manage.py collectstatic --noinput

EXPOSE 8000

CMD ["gunicorn", "Chat.wsgi:application", "--bind", "0.0.0.0:8000", "--workers", "3", "--timeout", "120"]
