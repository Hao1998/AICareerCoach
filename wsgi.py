"""
WSGI Entry Point

Use for production deployment:  gunicorn wsgi:app
Use for Flask-Migrate commands: flask --app wsgi db migrate

Both go through this module, so it tells them apart:
- Under gunicorn it builds the full app: production config by default, API
  keys validated, and the Job Scout scheduler started.
- Under the `flask` CLI (Flask sets FLASK_RUN_FROM_CLI before loading the app)
  it defaults to development config and skips API-key checks and the
  scheduler, so `flask db upgrade` works without XAI/Adzuna keys and never
  starts background jobs.
APP_ENV (or the legacy FLASK_ENV) overrides the config choice in both cases.
"""

# gevent monkey patching must happen before any other imports so that
# stdlib socket/threading/ssl are replaced with gevent-aware versions.
# This turns blocking I/O (Grok API, Adzuna, DB) into cooperative yields,
# allowing thousands of SSE streams to run on a small number of OS threads.
try:
    from gevent import monkey
    monkey.patch_all()
except ImportError:
    pass  # gevent not installed (e.g. during local dev with flask run)

import os
from dotenv import load_dotenv
load_dotenv()
from config import resolve_config_name
from factory import create_app

_running_flask_cli = os.environ.get('FLASK_RUN_FROM_CLI') == 'true'

env = resolve_config_name(default='development' if _running_flask_cli else 'production')

app = create_app(config_name=env, skip_api_check=_running_flask_cli)
