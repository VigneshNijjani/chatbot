# Medical Chatbot (modernized)

An AI-based FAQ chatbot for infectious-disease questions (COVID-19 intents),
with text and voice input, user accounts, and chat history. This is a
modernized rewrite of an older Django 2.1 / TensorFlow 1.14 project.

## What changed from the original project

- **Runtime**: Python 3.7 → 3.11, Django 2.1 → 5.0, TensorFlow 1.14/Keras
  2.3 (standalone `keras` package) → TensorFlow 2.15 `tensorflow.keras`.
- **Security**:
  - All raw, string-concatenated SQL (`"...VALUES('"+username+"'...)"`) was
    replaced with the Django ORM, which parameterizes queries and removes
    the SQL-injection risk.
  - Plain-text passwords are now hashed with Django's password hashers.
  - All secrets/credentials (`SECRET_KEY`, DB credentials) moved out of
    source and into environment variables (see `.env.example`).
  - Hardcoded Windows paths (`E:/vittal/March24/...`) removed.
  - Production security settings (HSTS, secure cookies, SSL redirect) are
    enabled automatically when `DJANGO_DEBUG=False`.
- **Correctness**: the original code stored the logged-in user in a
  process-global Python variable (`global uname`), which is broken for more
  than one concurrent user. Login state now uses Django sessions.
- **Startup performance**: the original app built and trained a full LSTM
  sequence-to-sequence model at *module import time* (i.e. every time the
  server process started), which could take minutes and required
  TensorFlow before the homepage could even render — even though the
  chatbot's actual answers come from TF-IDF similarity, not the LSTM. That
  training now lives in an explicit, offline management command
  (`python manage.py train_chatbot`) and the web app loads instantly.
- **Dependencies**: `requirements.txt` used to just be a list of `pip
  install ...` shell commands (not a valid `-r requirements.txt` file). It's
  now a real pinned requirements file.
- **Static files**: served via WhiteNoise with `collectstatic`, no
  Windows-only `ffmpeg.exe` binary shipped in the repo (the app now calls
  the system `ffmpeg` binary, matching how it's installed on Linux/Docker).
- **Translation**: swapped the unmaintained `googletrans==4.0.0rc1` (known
  to break due to Google API changes) for `deep-translator`, with a
  fallback to the original English text if translation fails, so a flaky
  third-party API never breaks the chatbot itself.
- Removed dead/junk files: `__pycache__`, `.pyc`, `Thumbs.db`, a 112 MB
  Windows `ffmpeg.exe` binary, an unused duplicate `model.h5` at the repo
  root, and an unused `test.csv` export.

## Project structure

```
Chat/                  Django project (settings, urls, wsgi/asgi)
ChatApp/                Main app: views, models, templates, static, chatbot engine
  chatbot.py            TF-IDF chatbot engine (lazy-loaded singleton)
  management/commands/train_chatbot.py   Offline LSTM training command
Dataset/covid-19.json   Intents dataset (patterns/responses)
model/                  Pretrained model.h5 + training history (optional)
requirements.txt
Dockerfile / docker-compose.yml
Procfile / runtime.txt  Render/Railway/Heroku-style deployment
.env.example
```

## Environment variables

See `.env.example` for the full list. Key ones:

| Variable | Purpose | Default |
|---|---|---|
| `DJANGO_SECRET_KEY` | Django secret key | required in production |
| `DJANGO_DEBUG` | Debug mode | `False` |
| `DJANGO_ALLOWED_HOSTS` | Comma-separated allowed hosts | `localhost,127.0.0.1` |
| `DATABASE_ENGINE` | `sqlite3` (default) or `mysql` | `sqlite3` |
| `DB_NAME`, `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD` | MySQL connection (if `DATABASE_ENGINE=mysql`) | — |
| `CHATBOT_TRANSLATE_TARGET` | Language code for the translated reply | `te` |

## Running locally

```bash
python3 -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt

cp .env.example .env            # then edit DJANGO_SECRET_KEY etc.

python manage.py migrate
python manage.py collectstatic --noinput
python manage.py runserver
```

Then open http://127.0.0.1:8000/index.html.

Or simply run `./run.sh`, which does the same thing (creates a venv,
installs dependencies, migrates, and starts the dev server).

### Optional: train the LSTM model

The chatbot answers questions using TF-IDF similarity and works without
this step. The "Train LSTM Model" screen just visualizes accuracy/loss from
a trained model:

```bash
python manage.py train_chatbot --epochs 150 --batch-size 50
```

This uses the existing `model/model.h5` and `model/lstm_history.pckl` if
you don't re-run it — those pretrained artifacts are already included.

### Verify the pretrained model loads

```bash
python manage.py verify_model
```

Loads `model/model.h5` with the current TensorFlow version, matches
weights against a freshly-built (identical) architecture, and runs one
prediction to confirm the model itself is still usable after the
TensorFlow 1.14 → 2.15 upgrade.

### Voice chatbot

The voice input feature shells out to the `ffmpeg` binary to convert
recorded audio to WAV before speech recognition. Install it via your
package manager (`apt install ffmpeg`, `brew install ffmpeg`, etc.) — it's
already installed in the provided Docker image.

## Database setup

By default the app uses SQLite (zero setup). To use MySQL instead:

```bash
DATABASE_ENGINE=mysql
DB_NAME=MedicalChatbot
DB_HOST=127.0.0.1
DB_PORT=3306
DB_USER=your_user
DB_PASSWORD=your_password
```

Then run `python manage.py migrate` — no manual `CREATE TABLE` statements
are needed anymore (see `DB.txt` for what the old manual process looked
like).

## Deployment

### Docker

```bash
docker build -t medical-chatbot .
docker run -p 8000:8000 --env-file .env medical-chatbot
```

### Docker Compose (app + MySQL)

```bash
cp .env.example .env
docker compose up --build
```

### Render / Railway

Both platforms can build directly from this repo:

- **Build command**: `pip install -r requirements.txt && python manage.py collectstatic --noinput`
- **Start command**: `gunicorn Chat.wsgi:application --bind 0.0.0.0:$PORT`
- Set the environment variables from `.env.example` in the platform's
  dashboard (at minimum `DJANGO_SECRET_KEY`, `DJANGO_ALLOWED_HOSTS`).
- `runtime.txt` pins the Python version; `Procfile` defines the release
  (migrate) and web (gunicorn) processes for Heroku-style buildpacks.

### Generic Linux VPS

```bash
pip install -r requirements.txt
python manage.py migrate
python manage.py collectstatic --noinput
gunicorn Chat.wsgi:application --bind 0.0.0.0:8000
```
Put nginx (or another reverse proxy) in front for TLS termination, or set
`DJANGO_SECURE_SSL_REDIRECT=False` if TLS is terminated elsewhere.

## Validation status (please read)

This project was developed and reviewed in a sandbox **with no network
access at all** (`pip`, `apt`, and DNS-resolvable HTTP requests to PyPI are
all blocked there). That means I could not literally run `pip install -r
requirements.txt`, `manage.py migrate/test/runserver`, etc. in that
environment — there is no way to genuinely pass those steps without
installable packages, and I'm not going to claim otherwise.

Here's exactly what **was** verified, and how:

- **Every `.py` file** compiles cleanly (`python -m py_compile`) — no
  syntax errors.
- **The chatbot's actual answer logic** (`ChatApp/chatbot.py`'s TF-IDF
  matching) was executed for real, standalone, using the `scikit-learn`/
  `numpy` that happened to be available in the sandbox (Django's `settings`
  import was stubbed out just enough to run it). It correctly loaded all
  142 question/answer pairs from `Dataset/covid-19.json`, matched known
  questions (case-insensitively), and gracefully handled empty input and
  nonsense input. See the "chatbot matching logic" test run in the project
  history for the exact input/output pairs checked.
- **Dataset loading and import paths** (`ChatApp.lstm_model`) were executed
  for real with plain Python — confirmed 142 pairs load correctly and the
  `ChatApp.*` absolute-import layout used by the management commands
  resolves correctly.
- **Every URL name used by `{% url %}` in every template** was
  cross-checked one-by-one against `ChatApp/urls.py` — no `NoReverseMatch`
  risk from a typo'd name.
- **Model/migration parity**: `ChatApp/migrations/0001_initial.py` was
  hand-verified field-by-field against `ChatApp/models.py` (types, options,
  `db_table` names). They match, so `makemigrations` should report "No
  changes detected" rather than trying to create a conflicting second
  migration.
- Fixed real bugs found during this audit: a `STATICFILES_STORAGE` choice
  that would have made `{% static %}` raise "Missing staticfiles manifest
  entry" if `runserver` were run before `collectstatic` in `DEBUG` mode
  (now uses manifest storage only when `DEBUG=False`); unused imports left
  over from the rewrite; an unnecessary/risky `apt` package in the
  Dockerfile (`PyMySQL` is pure Python — no `libmysqlclient-dev` needed).
- Added `ChatApp/lstm_model.py` (shared architecture builder) and a new
  `python manage.py verify_model` command that loads `model/model.h5` with
  the modern `tensorflow.keras` stack and runs a real prediction, plus an
  automated test for it (`LstmModelLoadingTests`) — directly addressing
  "TensorFlow model loads" / "predictions execute correctly".

**What still needs a networked machine (I cannot do this here):**

```bash
./validate.sh
```

This script reproduces the entire requested checklist end-to-end: fresh
venv with the target Python version, `pip install -r requirements.txt`,
`check`, `makemigrations --check`, `migrate`, `collectstatic`, `test`,
`verify_model`, then starts `runserver` and curls the home page, signup
page, login page, chatbot page, text-chatbot page, and a live `ChatData`
query, failing loudly on the first thing that breaks. Please run it (or the
steps individually) and paste me any error output — I'll fix it
immediately rather than guessing.

## Known limitations

- The chatbot only knows the intents in `Dataset/covid-19.json`; it isn't a
  general medical assistant and shouldn't be used for real medical advice.
- The LSTM model is trained/scored but isn't actually used to generate chat
  replies (this was true in the original project too) — replies come from
  TF-IDF cosine similarity against known patterns. `verify_model` confirms
  the model itself still loads and predicts correctly under modern
  TensorFlow, independent of that.
- Voice transcription depends on Google's free speech-recognition API via
  the `SpeechRecognition` package and on a local `ffmpeg` binary; both can
  be flaky or rate-limited.
- Translation uses an unofficial Google Translate wrapper (`deep-translator`)
  and falls back to English if the service is unreachable.
- The exact pinned package versions in `requirements.txt` could not be
  confirmed against the live PyPI index from this sandbox. If `pip install`
  reports a specific version as unavailable, relax that one pin (e.g. to
  the nearest compatible release) — everything else in the codebase targets
  the general Django 5.x / TensorFlow 2.15 (`tensorflow.keras`) APIs, not a
  specific patch version.

## Python & package versions

- Python 3.11
- Django 5.0.9
- TensorFlow 2.15 (`tensorflow-cpu`, using `tensorflow.keras`)
- See `requirements.txt` for the full pinned list.
#   c h a t b o t  
 