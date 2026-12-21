"""Optional Sentry setup for FastAPI error monitoring."""

from __future__ import annotations

import logging
import os

import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.logging import LoggingIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration


def _trace_sample_rate(environment: str) -> float:
    """Use full tracing locally and a conservative default elsewhere."""
    configured_rate = os.getenv("SENTRY_TRACES_SAMPLE_RATE", "").strip()
    if configured_rate:
        rate = float(configured_rate)
    elif environment.lower() in {"local", "development", "dev", "test"}:
        rate = 1.0
    else:
        rate = 0.1

    if not 0.0 <= rate <= 1.0:
        raise ValueError("SENTRY_TRACES_SAMPLE_RATE must be between 0 and 1")
    return rate


def configure_sentry(
    dsn: str | None = None,
    *,
    environment: str | None = None,
) -> bool:
    """Enable Sentry when a DSN is configured; keep local use credential-free."""
    configured_dsn = (
        dsn if dsn is not None else os.getenv("SENTRY_DSN", "")
    ).strip()
    if not configured_dsn:
        return False

    configured_environment = environment or os.getenv("SENTRY_ENVIRONMENT", "local")
    sentry_sdk.init(
        dsn=configured_dsn,
        integrations=[
            StarletteIntegration(),
            FastApiIntegration(),
            LoggingIntegration(
                level=logging.WARNING,
                sentry_logs_level=logging.WARNING,
                event_level=logging.ERROR,
                capture_sentry_logs=True,
            ),
        ],
        send_default_pii=False,
        environment=configured_environment,
        release=os.getenv("SENTRY_RELEASE") or None,
        traces_sample_rate=_trace_sample_rate(configured_environment),
    )
    return True


# This module is imported before FastAPI in the API entry point so the SDK
# installs its framework hooks before the application is constructed.
SENTRY_ENABLED = configure_sentry()
