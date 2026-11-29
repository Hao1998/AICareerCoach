"""
Application Configuration
"""
import os

# Absolute path to the project root — works regardless of the working directory
# the process is launched from (e.g. Claude Desktop spawning the MCP server).
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


class Config:
    """Base configuration"""
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        'DATABASE_URL',
        'sqlite:///' + os.path.join(_PROJECT_ROOT, 'instance', 'career_coach.db')
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {
        "pool_size": 10,
        "max_overflow": 20,
        "pool_timeout": 30,
        "pool_recycle": 1800,
        "pool_pre_ping": True,
    }
    REDIS_URL = os.environ.get('REDIS_URL', 'redis://localhost:6379/0')

    # Redis vector search experiment (opt-in). Code paths read these through
    # services/vector_backend.py and services/redis_client.py, which use
    # os.environ directly so they work without an app context.
    VECTOR_BACKEND = os.environ.get('VECTOR_BACKEND', '')
    REDIS_VECTOR_URL = os.environ.get('REDIS_VECTOR_URL', 'redis://localhost:6380/0')

    # Celery — decouples the Job Scout from the web process. When USE_CELERY is
    # true the scheduled scout runs via Celery Beat (run a worker + beat process)
    # instead of in-process APScheduler. Defaults off so dev works with no broker.
    USE_CELERY = os.environ.get('USE_CELERY', 'false').lower() == 'true'
    CELERY_BROKER_URL = os.environ.get('CELERY_BROKER_URL') or REDIS_URL
    CELERY_RESULT_BACKEND = os.environ.get('CELERY_RESULT_BACKEND') or REDIS_URL
    CELERY_CONFIG = {
        'task_acks_late': True,
        'worker_prefetch_multiplier': 1,
        'task_default_queue': 'scout',
        'timezone': 'UTC',
    }

    # API Keys (optional for migrations)
    XAI_API_KEY = os.environ.get('XAI_API_KEY')
    ADZUNA_APP_ID = os.environ.get('ADZUNA_APP_ID')
    ADZUNA_APP_KEY = os.environ.get('ADZUNA_APP_KEY')

    # Upload configuration — absolute so the server works from any working directory
    UPLOAD_FOLDER = os.path.join(_PROJECT_ROOT, 'uploads')

    # Job vector index — same reason
    JOB_VECTOR_INDEX = os.path.join(_PROJECT_ROOT, 'job_vector_index')

    # LangGraph checkpoint DB — absolute path so it lands in the instance folder
    # regardless of the working directory.  Override with CHECKPOINT_DB_PATH env
    # var to point at a PostgreSQL DSN (e.g. postgresql://user:pass@host/db) for
    # production; leave unset to use the default SQLite file in development.
    CHECKPOINT_DB_PATH = os.environ.get(
        'CHECKPOINT_DB_PATH',
        os.path.join(_PROJECT_ROOT, 'instance', 'checkpoints.db')
    )

    # Observability (all opt-in via env vars)
    OTEL_EXPORTER_ENDPOINT = os.environ.get('OTEL_EXPORTER_ENDPOINT')  # e.g. http://localhost:4317
    SENTRY_DSN = os.environ.get('SENTRY_DSN')

class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True

class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False

class TestConfig(Config):
    """Test configuration"""
    TESTING = True
    SQLALCHEMY_DATABASE_URI = 'sqlite:///:memory:'
    WTF_CSRF_ENABLED = False
    # SQLite in-memory doesn't support connection pool args; clear them.
    SQLALCHEMY_ENGINE_OPTIONS = {}

# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'test': TestConfig,
    'default': DevelopmentConfig
}


def resolve_config_name(default: str = 'development') -> str:
    """Pick the config class name for an entry point.

    APP_ENV wins. FLASK_ENV is still honoured for existing deployments, but
    Flask itself stopped reading it in 2.3, so new setups should use APP_ENV.
    Each entry point passes its own `default`: wsgi.py (gunicorn) defaults to
    'production' so a deployment that forgets to set the variable does not
    silently run with DEBUG on and the SECRET_KEY guard off.
    """
    name = os.environ.get('APP_ENV') or os.environ.get('FLASK_ENV') or default
    if name not in config:
        raise ValueError(
            f"Unknown APP_ENV/FLASK_ENV value {name!r}; "
            f"expected one of: {', '.join(sorted(config))}"
        )
    return name