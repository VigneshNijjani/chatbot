"""
Django settings for the Chat project (modernized for Django 5.x).

All environment-specific and secret values are read from environment
variables. See .env.example for the full list of supported variables.
"""

from pathlib import Path
import os

try:
    # Loads variables from a local .env file during development.
    # In production (Docker/Render/Railway) real environment variables are
    # injected by the platform, so this is a no-op if python-dotenv / the
    # .env file are not present.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def env_list(name, default=""):
    value = os.environ.get(name, default)
    return [item.strip() for item in value.split(",") if item.strip()]


BASE_DIR = Path(__file__).resolve().parent.parent

# ------------------------------------------------------------------
# Core / security
# ------------------------------------------------------------------
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY")
if not SECRET_KEY:
    if env_bool("DJANGO_DEBUG", True):
        # Safe, clearly-fake fallback so `manage.py` works out of the box in
        # local development. Never used when DEBUG is False.
        SECRET_KEY = "django-insecure-dev-only-change-me"
    else:
        raise RuntimeError(
            "DJANGO_SECRET_KEY environment variable must be set in production."
        )

DEBUG = env_bool("DJANGO_DEBUG", False)

ALLOWED_HOSTS = env_list("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1")

# Render/Railway expose the app on a platform-provided hostname.
RENDER_EXTERNAL_HOSTNAME = os.environ.get("RENDER_EXTERNAL_HOSTNAME")
if RENDER_EXTERNAL_HOSTNAME:
    ALLOWED_HOSTS.append(RENDER_EXTERNAL_HOSTNAME)

CSRF_TRUSTED_ORIGINS = env_list("DJANGO_CSRF_TRUSTED_ORIGINS", "")

# ------------------------------------------------------------------
# Applications
# ------------------------------------------------------------------
INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "ChatApp.apps.ChatappConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "Chat.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "Chat.wsgi.application"
ASGI_APPLICATION = "Chat.asgi.application"

# ------------------------------------------------------------------
# Database
# ------------------------------------------------------------------
# Defaults to SQLite so the project runs with zero extra setup. Set
# DATABASE_ENGINE=mysql (plus the DB_* variables) to use MySQL instead,
# e.g. in production.
if os.environ.get("DATABASE_ENGINE", "sqlite3").lower() == "mysql":
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.mysql",
            "NAME": os.environ.get("DB_NAME", "defaultdb"),
            "HOST": os.environ.get("DB_HOST"),
            "PORT": os.environ.get("DB_PORT", "3306"),
            "USER": os.environ.get("DB_USER"),
            "PASSWORD": os.environ.get("DB_PASSWORD"),
            "OPTIONS": {
                "charset": "utf8mb4",
            },
        }
    }
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / os.environ.get("SQLITE_NAME", "db.sqlite3"),
        }
    }

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# ------------------------------------------------------------------
# Password validation
# ------------------------------------------------------------------
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

# ------------------------------------------------------------------
# Internationalization
# ------------------------------------------------------------------
LANGUAGE_CODE = "en-us"
TIME_ZONE = os.environ.get("DJANGO_TIME_ZONE", "UTC")
USE_I18N = True
USE_TZ = True

# ------------------------------------------------------------------
# Static & media files
# ------------------------------------------------------------------
STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
# Manifest storage (which requires collectstatic to have already run and
# produced a manifest) is only used in production. In DEBUG mode we fall
# back to plain static storage so `runserver` works immediately, even
# before `collectstatic` has ever been run.
if DEBUG:
    STATICFILES_STORAGE = "django.contrib.staticfiles.storage.StaticFilesStorage"
else:
    STATICFILES_STORAGE = "whitenoise.storage.CompressedManifestStaticFilesStorage"

MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"

# ------------------------------------------------------------------
# Chatbot / ML configuration
# ------------------------------------------------------------------
# Where the trained intent-classifier artifacts live. Training
# itself happens offline via `manage.py train_chatbot`, never at app
# startup or inside a request.
CHATBOT_DATASET_PATH = BASE_DIR / "Dataset" / "covid-19.json"
CHATBOT_MODEL_DIR = BASE_DIR / "model"
CHATBOT_MODEL_PATH = CHATBOT_MODEL_DIR / "model.h5"
CHATBOT_HISTORY_PATH = CHATBOT_MODEL_DIR / "lstm_history.pckl"
CHATBOT_INTENT_MODEL_PATH = CHATBOT_MODEL_DIR / "intent_classifier.keras"
CHATBOT_INTENT_FINAL_MODEL_PATH = CHATBOT_MODEL_DIR / "intent_classifier_final.keras"
CHATBOT_INTENT_TOKENIZER_PATH = CHATBOT_MODEL_DIR / "intent_tokenizer.pkl"
CHATBOT_INTENT_CONFIG_PATH = CHATBOT_MODEL_DIR / "intent_config.pkl"
CHATBOT_TRANSLATE_TARGET = os.environ.get("CHATBOT_TRANSLATE_TARGET", "te")

# ------------------------------------------------------------------
# Production security hardening (only meaningful once DEBUG=False and the
# app is served over HTTPS, e.g. behind Render/Railway's proxy)
# ------------------------------------------------------------------
if not DEBUG:
    SECURE_SSL_REDIRECT = env_bool("DJANGO_SECURE_SSL_REDIRECT", True)
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_HSTS_SECONDS = int(os.environ.get("DJANGO_HSTS_SECONDS", "31536000"))
    SECURE_HSTS_INCLUDE_SUBDOMAINS = True
    SECURE_HSTS_PRELOAD = True
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    X_FRAME_OPTIONS = "DENY"

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "root": {"handlers": ["console"], "level": os.environ.get("DJANGO_LOG_LEVEL", "INFO")},
}
