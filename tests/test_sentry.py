"""Tests for optional Sentry startup and FastAPI instrumentation."""

import logging
from unittest.mock import patch

from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.logging import LoggingIntegration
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
    assert options["release"] is None
    assert options["traces_sample_rate"] == 1.0
    assert any(
        isinstance(item, FastApiIntegration) for item in options["integrations"]
    )
    assert any(
        isinstance(item, StarletteIntegration) for item in options["integrations"]
    )
    logging_integration = next(
        item
        for item in options["integrations"]
        if isinstance(item, LoggingIntegration)
    )
    assert logging_integration._breadcrumb_handler.level == logging.WARNING
    assert logging_integration._sentry_logs_handler.level == logging.WARNING
    assert logging_integration._handler.level == logging.ERROR


def test_configured_dsn_and_environment_can_come_from_env(monkeypatch):
    monkeypatch.setenv("SENTRY_DSN", "https://public@example.ingest.sentry.io/123")
    monkeypatch.setenv("SENTRY_ENVIRONMENT", "staging")
    with patch.object(observability.sentry_sdk, "init") as init:
        assert observability.configure_sentry() is True

    assert init.call_args.kwargs["environment"] == "staging"
    assert init.call_args.kwargs["dsn"] == "https://public@example.ingest.sentry.io/123"
    assert init.call_args.kwargs["traces_sample_rate"] == 0.1


def test_trace_sample_rate_can_be_overridden_and_is_validated(monkeypatch):
    monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "0.25")
    with patch.object(observability.sentry_sdk, "init") as init:
        assert observability.configure_sentry(
            "https://public@example.ingest.sentry.io/123",
            environment="production",
        )
    assert init.call_args.kwargs["traces_sample_rate"] == 0.25

    monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "1.1")
    with patch.object(observability.sentry_sdk, "init") as init:
        import pytest

        with pytest.raises(ValueError, match="between 0 and 1"):
            observability.configure_sentry(
                "https://public@example.ingest.sentry.io/123",
                environment="production",
            )
    init.assert_not_called()


def test_release_can_be_configured_from_environment(monkeypatch):
    monkeypatch.setenv("SENTRY_RELEASE", "test-release")
    with patch.object(observability.sentry_sdk, "init") as init:
        assert observability.configure_sentry(
            "https://public@example.ingest.sentry.io/123",
            environment="production",
        )
    assert init.call_args.kwargs["release"] == "test-release"
