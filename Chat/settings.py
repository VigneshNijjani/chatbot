import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


# ============================================================
# ENVIRONMENT HELPERS
# ============================================================

def env_bool(name, default=False):
    value = os.environ.get(name)

    if value is None:
        return default

    return value.strip().lower() in ("1", "true", "yes", "on")


def env_list(name, default=""):
    value = os.environ.get(name, default)

    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


# ============================================================
# CORE / SECURITY
# ============================================================

DEBUG = env_bool("DJANGO_DEBUG", False)

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY")

if not SECRET_KEY:
    if DEBUG:
        SECRET_KEY = "django-insecure-dev-only-change-me"
    else:
        raise RuntimeError(
            "DJANGO_SECRET_KEY environment variable must be set in production."
        )


# ============================================================
# ALLOWED HOSTS
# ============================================================

ALLOWED_HOSTS = env_list(
    "DJANGO_ALLOWED_HOSTS",
    "127.0.0.1,localhost",
)

# Render automatically provides this variable.
RENDER_EXTERNAL_HOSTNAME = os.environ.get(
    "RENDER_EXTERNAL_HOSTNAME"
)

if RENDER_EXTERNAL_HOSTNAME:
    if RENDER_EXTERNAL_HOSTNAME not in ALLOWED_HOSTS:
        ALLOWED_HOSTS.append(RENDER_EXTERNAL_HOSTNAME)


# ============================================================
# CSRF
# ============================================================

CSRF_TRUSTED_ORIGINS = env_list(
    "DJANGO_CSRF_TRUSTED_ORIGINS",
    "",
)


# ============================================================
# APPLICATIONS
# ============================================================

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",

    "ChatApp.apps.ChatappConfig",
]


# ============================================================
# MIDDLEWARE
# ============================================================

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


# ============================================================
# URLS / TEMPLATES
# ============================================================

ROOT_URLCONF = "Chat.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",

        "DIRS": [
            BASE_DIR / "templates"
        ],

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


# ============================================================
# DATABASE
# ============================================================
#
# LOCAL:
#     DATABASE_ENGINE=sqlite3
#
# RENDER:
#     DATABASE_ENGINE=mysql
#
# ============================================================

DATABASE_ENGINE = os.environ.get(
    "DATABASE_ENGINE",
    "sqlite3"
).lower()


if DATABASE_ENGINE == "mysql":

    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.mysql",

            "NAME": os.environ.get(
                "DB_NAME"
            ),

            "USER": os.environ.get(
                "DB_USER"
            ),

            "PASSWORD": os.environ.get(
                "DB_PASSWORD"
            ),

            "HOST": os.environ.get(
                "DB_HOST"
            ),

            "PORT": os.environ.get(
                "DB_PORT",
                "3306"
            ),

            "OPTIONS": {
                "charset": "utf8mb4",
                "connect_timeout": 10,
            },
        }
    }

else:

    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",

            "NAME": BASE_DIR / os.environ.get(
                "SQLITE_NAME",
                "db.sqlite3"
            ),
        }
    }


DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"


# ============================================================
# PASSWORD VALIDATION
# ============================================================

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME":
        "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },

    {
        "NAME":
        "django.contrib.auth.password_validation.MinimumLengthValidator",
    },

    {
        "NAME":
        "django.contrib.auth.password_validation.CommonPasswordValidator",
    },

    {
        "NAME":
        "django.contrib.auth.password_validation.NumericPasswordValidator",
    },
]


# ============================================================
# INTERNATIONALIZATION
# ============================================================

LANGUAGE_CODE = "en-us"

TIME_ZONE = os.environ.get(
    "DJANGO_TIME_ZONE",
    "UTC"
)

USE_I18N = True

USE_TZ = True


# ============================================================
# STATIC FILES
# ============================================================

STATIC_URL = "/static/"

STATIC_ROOT = BASE_DIR / "staticfiles"


if DEBUG:

    STATICFILES_STORAGE = (
        "django.contrib.staticfiles.storage.StaticFilesStorage"
    )

else:

    STATICFILES_STORAGE = (
        "whitenoise.storage.CompressedManifestStaticFilesStorage"
    )


# ============================================================
# MEDIA
# ============================================================

MEDIA_URL = "/media/"

MEDIA_ROOT = BASE_DIR / "media"


# ============================================================
# CHATBOT / MACHINE LEARNING
# ============================================================

CHATBOT_DATASET_PATH = (
    BASE_DIR
    / "Dataset"
    / "covid-19.json"
)

CHATBOT_MODEL_DIR = (
    BASE_DIR
    / "model"
)

CHATBOT_MODEL_PATH = (
    CHATBOT_MODEL_DIR
    / "model.h5"
)

CHATBOT_HISTORY_PATH = (
    CHATBOT_MODEL_DIR
    / "lstm_history.pckl"
)


# Intent-classifier artifacts
CHATBOT_INTENT_MODEL_PATH = (
    CHATBOT_MODEL_DIR
    / "intent_classifier.keras"
)

CHATBOT_INTENT_FINAL_MODEL_PATH = (
    CHATBOT_MODEL_DIR
    / "intent_classifier_final.keras"
)

CHATBOT_INTENT_TOKENIZER_PATH = (
    CHATBOT_MODEL_DIR
    / "intent_tokenizer.pkl"
)

CHATBOT_INTENT_CONFIG_PATH = (
    CHATBOT_MODEL_DIR
    / "intent_config.pkl"
)


#

CHATBOT_SEQ2SEQ_MODEL_PATH = (
    CHATBOT_MODEL_DIR
    / "best_model.keras"
)

CHATBOT_TOKENIZER_PATH = (
    CHATBOT_MODEL_DIR
    / "tokenizer.pkl"
)

CHATBOT_MODEL_CONFIG_PATH = (
    CHATBOT_MODEL_DIR
    / "model_config.pkl"
)


CHATBOT_TRANSLATE_TARGET = os.environ.get(
    "CHATBOT_TRANSLATE_TARGET",
    "te"
)


# ============================================================
# PRODUCTION SECURITY
# ============================================================

if not DEBUG:

    SECURE_SSL_REDIRECT = env_bool(
        "DJANGO_SECURE_SSL_REDIRECT",
        True
    )

    SESSION_COOKIE_SECURE = True

    CSRF_COOKIE_SECURE = True

    SECURE_HSTS_SECONDS = int(
        os.environ.get(
            "DJANGO_HSTS_SECONDS",
            "31536000"
        )
    )

    SECURE_HSTS_INCLUDE_SUBDOMAINS = False

    SECURE_HSTS_PRELOAD = False

    SECURE_PROXY_SSL_HEADER = (
        "HTTP_X_FORWARDED_PROTO",
        "https",
    )

    X_FRAME_OPTIONS = "DENY"

    SECURE_CONTENT_TYPE_NOSNIFF = True

    SECURE_REFERRER_POLICY = "same-origin"


# ============================================================
# LOGGING
# ============================================================

LOGGING = {
    "version": 1,

    "disable_existing_loggers": False,

    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
        },
    },

    "root": {
        "handlers": ["console"],

        "level": os.environ.get(
            "DJANGO_LOG_LEVEL",
            "INFO"
        ),
    },
}