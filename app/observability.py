"""Optional Sentry setup for FastAPI error monitoring."""

from __future__ import annotations

import os

import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration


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

    sentry_sdk.init(
        dsn=configured_dsn,
        integrations=[StarletteIntegration(), FastApiIntegration()],
        send_default_pii=False,
        environment=environment or os.getenv("SENTRY_ENVIRONMENT", "local"),
    )
    return True


# This module is imported before FastAPI in the API entry point so the SDK
# installs its framework hooks before the application is constructed.
SENTRY_ENABLED = configure_sentry()
