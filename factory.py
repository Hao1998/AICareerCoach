"""
Application Factory

Creates and configures the Flask application.
- Registers all blueprints (controllers)
- Initialises extensions (db, login, migrate)
- Registers template filters
- Starts the scheduler
"""

import hashlib
import json
import os

from flask import Flask, jsonify, render_template, request, url_for
from flask_login import LoginManager, current_user
from flask_migrate import Migrate
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from langchain_core.globals import set_llm_cache
from flask_socketio import SocketIO

from models import db, User
from config import config
from services.semantic_cache import SemanticCache

login_manager = LoginManager()
migrate = Migrate()
socketio = SocketIO()


def _rate_limit_key():
    """Use authenticated user ID as the rate-limit key, fall back to IP."""
    if current_user.is_authenticated:
        return f"user:{current_user.id}"
    return get_remote_address()


limiter = Limiter(
    key_func=_rate_limit_key,
    default_limits=[],
    storage_uri=os.environ.get('REDIS_URL', 'memory://'),
)


def _is_sqlite(application) -> bool:
    uri = application.config.get("SQLALCHEMY_DATABASE_URI", "")
    return uri.startswith("sqlite")


def _register_sqlite_vec(application):
    """Load the sqlite-vec extension on every new DBAPI connection (SQLite only)."""
    if not _is_sqlite(application):
        return
    try:
        import sqlite_vec
        from sqlalchemy import event

        with application.app_context():
            engine = application.extensions['sqlalchemy'].engine

        @event.listens_for(engine, "connect")
        def _load_vec(dbapi_conn, _record):
            dbapi_conn.enable_load_extension(True)
            sqlite_vec.load(dbapi_conn)
            dbapi_conn.enable_load_extension(False)

    except ImportError:
        application.logger.warning("sqlite-vec not installed; memory ANN search unavailable")


def create_app(config_name='default', skip_api_check=False):
    """
    Create and configure the Flask application.

    Args:
        config_name: 'development', 'production', or 'test'
        skip_api_check: Skip API key validation AND scheduler setup. For
            CLI/maintenance use (migrations, scripts, tests) only — a serving
            process must pass False or the Job Scout never runs. wsgi.py sets
            it only when loaded by the `flask` CLI.
    """
    app = Flask(__name__)
    app.config.from_object(config[config_name])

    # ── Semantic LLM Cache ────────────────────────────────────────────────────
    # whose meaning is close enough (cosine similarity >= 0.90).
    # This means rephrased queries like "analyze my resume" and "review my CV"
    # both hit the same cached response — unlike exact-match caching.
    # Uses the same HuggingFace embedding model already used for job matching.
    from services.semantic_cache import DEFAULT_BYPASS_PREFIXES
    set_llm_cache(SemanticCache(
        embedding_model=None,
        score_threshold=0.90,
        ttl_seconds=3600,
        # Prompts that must never be semantically cached — see DEFAULT_BYPASS_PREFIXES.
        bypass_prefixes=DEFAULT_BYPASS_PREFIXES,
    ))

    # ── Observability ─────────────────────────────────────────────────────────
    from services.logging_config import configure_logging
    from services.telemetry import init_request_id, init_telemetry, init_sentry

    configure_logging(app)
    init_request_id(app)
    init_telemetry(app)
    init_sentry(app)

    # ── Extensions ────────────────────────────────────────────────────────────
    db.init_app(app)
    _register_sqlite_vec(app)
    # Redis vector search experiment: no-op unless VECTOR_BACKEND=redis.
    from services.vector_outbox import register_outbox_listener
    register_outbox_listener(db.session)
    from jobs.redis_vectors_cli import redis_vectors_cli
    app.cli.add_command(redis_vectors_cli)
    migrate.init_app(app, db)
    login_manager.init_app(app)
    limiter.init_app(app)
    # message_queue is only needed for multi-worker gunicorn (routes SocketIO
    # events through Redis so all workers see them). For single-process dev
    # (python app.py) it causes a startup deadlock — skip it in development.
    _mq = None if config_name == 'development' else app.config.get('REDIS_URL')
    socketio.init_app(app,
        cors_allowed_origins="*",
        async_mode='gevent',
        message_queue=_mq,
    )

    login_manager.login_view = 'auth.login'
    login_manager.login_message = 'Please log in to access this page.'
    login_manager.login_message_category = 'info'

    @login_manager.user_loader
    def load_user(user_id):
        return User.query.get(int(user_id))

    # ── Directories ───────────────────────────────────────────────────────────
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['JOB_VECTOR_INDEX'], exist_ok=True)

    # ── Blueprints ────────────────────────────────────────────────────────────
    from controllers.auth_controller import auth_bp
    from controllers.resume_controller import resume_bp
    from controllers.job_controller import job_bp
    from controllers.agent_controller import agent_bp
    from controllers.chat_controller import chat_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(resume_bp)
    app.register_blueprint(job_bp)
    app.register_blueprint(agent_bp)
    app.register_blueprint(chat_bp)

    import controllers.ws_chat_controller  # noqa: F401 — registers SocketIO events

    # ── Template Filters ──────────────────────────────────────────────────────
    @app.template_filter('from_json')
    def from_json_filter(value):
        if value:
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                return []
        return []

    @app.template_filter('local_time')
    def local_time_filter(dt, timezone='UTC', fmt='%B %d, %Y at %I:%M %p'):
        if dt is None:
            return 'N/A'
        from zoneinfo import ZoneInfo
        utc_dt = dt.replace(tzinfo=ZoneInfo('UTC'))
        local_dt = utc_dt.astimezone(ZoneInfo(timezone))
        return local_dt.strftime(fmt)

    # ── Static asset cache-busting ─────────────────────────────────────────
    app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 31536000

    @app.context_processor
    def asset_hash():
        _cache = {}
        def hashed_url(filename):
            if filename in _cache:
                return _cache[filename]
            filepath = os.path.join(app.static_folder, filename)
            try:
                with open(filepath, 'rb') as f:
                    h = hashlib.md5(f.read()).hexdigest()[:8]
                result = url_for('static', filename=filename) + '?v=' + h
            except FileNotFoundError:
                result = url_for('static', filename=filename)
            _cache[filename] = result
            return result
        return {'hashed_url': hashed_url}

    # ── Health checks ─────────────────────────────────────────────────────────
    # /health is liveness: "is this process able to serve requests?" It must
    # not depend on the DB or Redis — the Docker HEALTHCHECK uses it, and a
    # Redis blip would otherwise mark every web container unhealthy at once.
    # /ready is readiness: "should traffic be routed here?" — it checks the
    # dependencies.
    @app.route('/health')
    def health():
        return jsonify({"status": "ok"}), 200

    @app.route('/ready')
    def ready():
        from sqlalchemy import text
        from services.redis_client import get_redis
        checks = {"db": False, "redis": False}
        try:
            db.session.execute(text("SELECT 1"))
            checks["db"] = True
        except Exception:
            pass
        try:
            get_redis().ping()
            checks["redis"] = True
        except Exception:
            pass
        # With Celery, scheduled scouts run in the Beat process and the web
        # process's AgentScheduler is never started (it only serves manual
        # "Check Now" runs), so its running state says nothing about readiness.
        if not app.config.get('USE_CELERY'):
            scheduler = app.extensions.get('scheduler')
            checks["scheduler"] = scheduler.is_running() if scheduler else False
        all_ok = all(checks.values())
        return jsonify({"status": "ready" if all_ok else "not_ready", **checks}), 200 if all_ok else 503

    # ── Global error handlers ────────────────────────────────────────────────
    def _wants_json():
        return request.is_json or request.path.startswith('/api/')

    @app.errorhandler(404)
    def not_found(e):
        if _wants_json():
            return jsonify({"success": False, "error": "Not found"}), 404
        return render_template('errors/404.html'), 404

    @app.errorhandler(500)
    def server_error(e):
        if _wants_json():
            return jsonify({"success": False, "error": "Internal server error"}), 500
        return render_template('errors/500.html'), 500

    @app.errorhandler(Exception)
    def unhandled_exception(e):
        # HTTPException subclasses (404, 405, etc.) should keep their own status code
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return e
        app.logger.exception("Unhandled exception: %s", e)
        if _wants_json():
            return jsonify({"success": False, "error": "An unexpected error occurred"}), 500
        return render_template('errors/500.html'), 500

    # ── Scheduler ─────────────────────────────────────────────────────────────
    if not skip_api_check:
        from jobs.scheduler import init_scheduler, AgentScheduler
        from jobs.scout_agent import JobScoutAgent

        if app.config.get('USE_CELERY'):
            # Scheduled scouts run via Celery Beat (separate worker/beat process),
            # so the in-process APScheduler cron is NOT started. A scheduler object
            # is still created for manual "Check Now" triggers, which run directly.
            from tasks.celery_app import make_celery
            make_celery(app)
            app.extensions['scheduler'] = AgentScheduler(app, JobScoutAgent)
            app.logger.info("Celery enabled: scheduled scouts via Beat; APScheduler cron disabled.")
        else:
            app.extensions['scheduler'] = init_scheduler(app, JobScoutAgent)

    _validate_config(app, skip_api_check)

    return app


def _validate_config(app, skip_api_check=False):
    """Fail fast on insecure or missing configuration.

    The SECRET_KEY check runs on every real startup — including the production
    gunicorn entry point (wsgi.py) which passes skip_api_check=True — because a
    default/blank signing key lets anyone forge session cookies. API-key checks
    stay gated behind skip_api_check so `flask db migrate` can run without them.
    """
    is_production = not app.config.get('DEBUG') and not app.config.get('TESTING')

    if is_production:
        secret = app.config.get('SECRET_KEY')
        if not secret or secret == 'dev-secret-key-change-in-production':
            raise RuntimeError(
                "SECRET_KEY must be set to a secure random value in production. "
                "The default development key allows session-cookie forgery. "
                "Set the SECRET_KEY environment variable."
            )

    if skip_api_check:
        return

    if not app.config.get('XAI_API_KEY'):
        raise RuntimeError(
            "XAI_API_KEY environment variable is not set. "
            "Please set it in your environment or .env file."
        )

    # Adzuna powers job fetching. Hard-fail in production; warn in development
    # so contributors can work on non-job features without the credentials.
    adzuna_missing = [
        k for k in ('ADZUNA_APP_ID', 'ADZUNA_APP_KEY') if not app.config.get(k)
    ]
    if adzuna_missing:
        msg = f"Adzuna credentials not set: {', '.join(adzuna_missing)}"
        if is_production:
            raise RuntimeError(msg + " — required in production for job fetching.")
        app.logger.warning("%s — Adzuna job fetching will fail until they are set.", msg)
