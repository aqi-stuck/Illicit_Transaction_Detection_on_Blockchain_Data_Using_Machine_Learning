"""Tests for optional Sentry startup and FastAPI instrumentation."""

from unittest.mock import patch

from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration

from app import observability


def test_sentry_is_disabled_without_a_dsn(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    with patch.object(observability.sentry_sdk, "init") as init:
        assert observability.configure_sentry() is False
    init.assert_not_called()


def test_blank_dsn_does_not_initialize_sentry():
    with patch.object(observability.sentry_sdk, "init") as init:
        assert observability.configure_sentry("  ") is False
    init.assert_not_called()


def test_configured_dsn_enables_fastapi_and_starlette_integrations():
    with patch.object(observability.sentry_sdk, "init") as init:
        enabled = observability.configure_sentry(
            "https://public@example.ingest.sentry.io/123",
            environment="test",
        )

    assert enabled is True
    options = init.call_args.kwargs
    assert options["dsn"] == "https://public@example.ingest.sentry.io/123"
    assert options["environment"] == "test"
    assert options["send_default_pii"] is False
    assert any(
        isinstance(item, FastApiIntegration) for item in options["integrations"]
    )
    assert any(
        isinstance(item, StarletteIntegration) for item in options["integrations"]
    )


def test_configured_dsn_and_environment_can_come_from_env(monkeypatch):
    monkeypatch.setenv("SENTRY_DSN", "https://public@example.ingest.sentry.io/123")
    monkeypatch.setenv("SENTRY_ENVIRONMENT", "staging")
    with patch.object(observability.sentry_sdk, "init") as init:
        assert observability.configure_sentry() is True

    assert init.call_args.kwargs["environment"] == "staging"
    assert init.call_args.kwargs["dsn"] == "https://public@example.ingest.sentry.io/123"
