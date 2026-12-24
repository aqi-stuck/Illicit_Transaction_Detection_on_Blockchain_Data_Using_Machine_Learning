"""Check the provisioned high-drift alert and its Compose wiring."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path):
    with (ROOT / path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def test_grafana_datasource_and_alert_are_mounted():
    compose = load_yaml("app/docker-compose.yml")
    volumes = compose["services"]["grafana"]["volumes"]
    assert (
        "./grafana/provisioning/datasources:/etc/grafana/provisioning/datasources:ro"
        in volumes
    )
    assert (
        "./grafana/provisioning/alerting:/etc/grafana/provisioning/alerting:ro"
        in volumes
    )
    assert (
        "./grafana/provisioning/dashboards:/etc/grafana/provisioning/dashboards:ro"
        in volumes
    )
    assert "./grafana/dashboards:/var/lib/grafana/dashboards:ro" in volumes


def test_high_drift_alert_uses_the_provisioned_prometheus_datasource():
    datasource = load_yaml("app/grafana/provisioning/datasources/prometheus.yml")
    alert = load_yaml("app/grafana/provisioning/alerting/high-drift.yml")
    prometheus = datasource["datasources"][0]
    group = alert["groups"][0]
    rule = group["rules"][0]
    queries = {query["refId"]: query for query in rule["data"]}

    assert alert["apiVersion"] == 1
    assert prometheus["uid"] == "elliptic-prometheus"
    assert prometheus["url"] == "http://prometheus:9090"
    assert group["interval"] == "20s"  # Grafana's scheduler requires 10s multiples.
    assert rule["uid"] == "elliptic-high-drift"
    assert rule["condition"] == "C"
    assert queries["A"]["datasourceUid"] == prometheus["uid"]
    assert queries["A"]["model"]["instant"] is True
    assert queries["A"]["model"]["expr"] == (
        "illicit_drift_psi and on(job, instance) "
        "(illicit_drift_window_size >= 500)"
    )
    assert queries["B"]["model"]["expression"] == "A"
    assert queries["B"]["model"]["reducer"] == "last"
    assert queries["C"]["model"]["expression"] == "$B > 0.25"
    assert rule["for"] == "1m"
    assert rule["noDataState"] == "NoData"
    assert rule["execErrState"] == "Error"


def test_prometheus_scrapes_the_api_that_publishes_the_gauges():
    prometheus = load_yaml("configs/prometheus.yml")
    scrape = prometheus["scrape_configs"][0]
    assert prometheus["global"]["scrape_interval"] == "5s"
    assert scrape["metrics_path"] == "/metrics"
    assert "api:8000" in scrape["static_configs"][0]["targets"]


def test_dashboard_provider_loads_the_provisioned_file():
    provider = load_yaml("app/grafana/provisioning/dashboards/dashboards.yml")
    settings = provider["providers"][0]
    assert settings["type"] == "file"
    assert settings["folder"] == "Elliptic monitoring"
    assert settings["updateIntervalSeconds"] == 30
    assert settings["options"]["path"] == "/var/lib/grafana/dashboards"
    assert settings["allowUiUpdates"] is False
    assert settings["disableDeletion"] is True


def test_dashboard_covers_traffic_latency_drift_and_delayed_performance():
    dashboard_path = ROOT / "app/grafana/dashboards/elliptic-monitoring.json"
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    panels = {panel["title"]: panel for panel in dashboard["panels"]}

    assert dashboard["uid"] == "elliptic-monitoring"
    assert dashboard["title"] == "Elliptic transaction monitoring"
    assert dashboard["refresh"] == "5s"
    assert dashboard["time"]["from"] == "now-15m"
    assert {
        "Prediction traffic by decision",
        "Flagged-illicit share",
        "Prediction latency",
        "Worst feature drift (PSI)",
        "Rolling illicit precision and recall",
        "Monitoring window sizes",
        "Prediction-pipeline errors",
        "Interpreting this demo",
    }.issubset(panels)

    for panel in panels.values():
        if panel["type"] != "text":
            assert panel["datasource"]["uid"] == "elliptic-prometheus"

    query_text = "\n".join(
        target.get("expr", "")
        for panel in panels.values()
        for target in panel.get("targets", [])
    )
    for metric in (
        "illicit_predictions_total",
        "illicit_prediction_latency_seconds_bucket",
        "illicit_drift_psi",
        "illicit_drift_window_size",
        "illicit_rolling_precision",
        "illicit_rolling_recall",
        "illicit_rolling_window_size",
        "illicit_prediction_errors_total",
    ):
        assert metric in query_text
    assert "predicted_label" in panels["Flagged-illicit share"]["targets"][0]["expr"]
    assert "histogram_quantile" in panels["Prediction latency"]["targets"][0]["expr"]
    assert all(
        "[30s]" in expression
        for expression in query_text.splitlines()
        if "rate(" in expression
    )
    assert "not a live blockchain feed" in panels["Interpreting this demo"]["options"]["content"]
