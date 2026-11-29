"""
tests/test_runtime_entrypoints.py
=================================
Guards for how the app boots in production vs. maintenance commands.

Regression covered: wsgi.py used to call create_app(skip_api_check=True)
unconditionally so `flask db migrate` would work without API keys — but that
flag also skips scheduler setup, so under gunicorn the Job Scout never ran and
"Check Now" crashed on a missing scheduler. It also defaulted FLASK_ENV to
'development', so a deployment that didn't set it ran with DEBUG on and the
SECRET_KEY guard off.

Also covers the /health (liveness) vs /ready (readiness) split.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from config import resolve_config_name
from factory import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ── resolve_config_name ──────────────────────────────────────────────────────

@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("FLASK_ENV", raising=False)
    return monkeypatch


def test_resolve_config_name_uses_default_when_unset(clean_env):
    assert resolve_config_name(default="production") == "production"
    assert resolve_config_name() == "development"


def test_resolve_config_name_app_env_wins_over_flask_env(clean_env):
    clean_env.setenv("FLASK_ENV", "development")
    clean_env.setenv("APP_ENV", "production")
    assert resolve_config_name(default="test") == "production"


def test_resolve_config_name_falls_back_to_legacy_flask_env(clean_env):
    clean_env.setenv("FLASK_ENV", "test")
    assert resolve_config_name(default="production") == "test"


def test_resolve_config_name_rejects_unknown_value(clean_env):
    # A typo must fail loudly, not silently fall back to some other config.
    clean_env.setenv("APP_ENV", "prod")
    with pytest.raises(ValueError, match="prod"):
        resolve_config_name()


# ── wsgi.py, booted in a subprocess like gunicorn / the flask CLI would ─────

_PROBE = """
import json, wsgi
app = wsgi.app
sched = app.extensions.get('scheduler')
out = {
    'env': wsgi.env,
    'debug': app.debug,
    'has_scheduler': sched is not None,
    'scheduler_running': bool(sched and sched.is_running()),
}
if sched:
    sched.stop()
print('PROBE ' + json.dumps(out))
"""


def _boot_wsgi(tmp_path, **overrides):
    """Import wsgi.py in a fresh interpreter and report how the app was built.

    Every variable the boot path reads is set explicitly: load_dotenv() never
    overrides an existing variable, so a developer's .env cannot leak in.
    """
    env = {k: v for k, v in os.environ.items()
           if k not in ("APP_ENV", "FLASK_ENV", "FLASK_RUN_FROM_CLI")}
    env.update({
        "SECRET_KEY": "test-only-not-the-dev-default",
        "XAI_API_KEY": "xai-test-key",
        "ADZUNA_APP_ID": "test-id",
        "ADZUNA_APP_KEY": "test-key",
        "DATABASE_URL": f"sqlite:///{tmp_path / 'app.db'}",
        "CHECKPOINT_DB_PATH": str(tmp_path / "checkpoints.db"),
        "USE_CELERY": "false",
        "VECTOR_BACKEND": "",
        "SENTRY_DSN": "",
        "OTEL_EXPORTER_ENDPOINT": "",
    })
    env.update(overrides)
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=180,
    )
    probe_lines = [l for l in result.stdout.splitlines() if l.startswith("PROBE ")]
    assert result.returncode == 0 and probe_lines, (
        f"wsgi import failed (rc={result.returncode})\n"
        f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
    return json.loads(probe_lines[-1][len("PROBE "):])


def test_wsgi_under_gunicorn_defaults_to_production_and_starts_scheduler(tmp_path):
    out = _boot_wsgi(tmp_path)
    assert out["env"] == "production"
    assert out["debug"] is False
    assert out["has_scheduler"] is True
    assert out["scheduler_running"] is True


def test_wsgi_under_flask_cli_skips_scheduler_and_api_keys(tmp_path):
    # `flask --app wsgi db upgrade` must work without XAI/Adzuna keys and
    # must never start background scout jobs.
    out = _boot_wsgi(
        tmp_path,
        FLASK_RUN_FROM_CLI="true",
        XAI_API_KEY="",
        ADZUNA_APP_ID="",
        ADZUNA_APP_KEY="",
    )
    assert out["env"] == "development"
    assert out["has_scheduler"] is False


def test_wsgi_honours_app_env_override(tmp_path):
    out = _boot_wsgi(tmp_path, APP_ENV="development")
    assert out["env"] == "development"
    assert out["debug"] is True


# ── /health and /ready ───────────────────────────────────────────────────────

class _DeadRedis:
    def ping(self):
        raise ConnectionError("redis is down")


class _LiveRedis:
    def ping(self):
        return True


@pytest.fixture
def app():
    return create_app("test", skip_api_check=True)


def test_health_is_liveness_only_and_ignores_redis(app, monkeypatch):
    import services.redis_client as redis_client
    monkeypatch.setattr(redis_client, "get_redis", lambda: _DeadRedis())

    resp = app.test_client().get("/health")

    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok"}


def test_ready_reports_not_ready_when_redis_is_down(app, monkeypatch):
    import services.redis_client as redis_client
    monkeypatch.setattr(redis_client, "get_redis", lambda: _DeadRedis())

    resp = app.test_client().get("/ready")

    assert resp.status_code == 503
    body = resp.get_json()
    assert body["status"] == "not_ready"
    assert body["db"] is True
    assert body["redis"] is False


def test_ready_ignores_web_scheduler_when_celery_runs_the_scouts(app, monkeypatch):
    # With USE_CELERY the web process's AgentScheduler is never started, so it
    # must not keep /ready at 503 forever.
    import services.redis_client as redis_client
    monkeypatch.setattr(redis_client, "get_redis", lambda: _LiveRedis())
    app.config["USE_CELERY"] = True

    resp = app.test_client().get("/ready")

    assert resp.status_code == 200
    assert "scheduler" not in resp.get_json()


def test_ready_requires_running_scheduler_without_celery(app, monkeypatch):
    import services.redis_client as redis_client
    monkeypatch.setattr(redis_client, "get_redis", lambda: _LiveRedis())
    app.config["USE_CELERY"] = False
    app.extensions.pop("scheduler", None)

    resp = app.test_client().get("/ready")

    assert resp.status_code == 503
    assert resp.get_json()["scheduler"] is False
