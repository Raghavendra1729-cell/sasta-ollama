import json
import logging
import re
from pathlib import Path

from app.services.prometheus import render_metrics
from tests.fakes import FakeModel
from tests.test_scheduler import make_engine, manual_scheduler, request, run_turns

MONITORING = Path(__file__).resolve().parents[2] / "monitoring"
METRIC = re.compile(r"sasta_[a-z_]+")


def run_two(scheduler):
    pairs = [request("hello", 6), request("a longer question", 4)]
    for req, _ in pairs:
        scheduler.submit(req)
        scheduler._turn()
    run_turns(scheduler, [sink for _, sink in pairs])
    return pairs


def test_every_metric_in_the_dashboard_and_the_alerts_is_exported():
    scheduler = manual_scheduler()
    run_two(scheduler)
    text = render_metrics(scheduler.stats(), scheduler.engine.prefix_cache.stats(), {})
    exported = {line.split("{")[0].split(" ")[0] for line in text.splitlines()}
    dashboard = json.loads((MONITORING / "grafana/dashboards/sasta.json").read_text())
    queries = [t["expr"] for panel in dashboard["panels"] for t in panel["targets"]]
    queries += re.findall(r"expr: (.*)", (MONITORING / "alerts.yml").read_text())
    used = {name for query in queries for name in METRIC.findall(query)}
    assert used and used <= exported, used - exported


def test_prefill_passes_are_counted():
    scheduler = manual_scheduler(engine=make_engine(FakeModel(), chunk=8))
    req, sink = request(ids=list(range(1, 22)), max_tokens=2)
    scheduler.submit(req)
    run_turns(scheduler, [sink])
    assert scheduler.stats()["prefill_pass_histogram"]["count"] == 3


def test_each_request_logs_its_start_and_finish_without_its_text(caplog):
    scheduler = manual_scheduler()
    with caplog.at_level(logging.INFO, logger="sasta_ollama.scheduler"):
        pairs = run_two(scheduler)
    lines = {(r.getMessage(), r.fields["request_id"]): r.fields for r in caplog.records}
    for req, _ in pairs:
        assert ("request queued", req.id) in lines
        done = lines["request finished", req.id]
        assert done["finish_reason"] == "length" and done["decode_tokens"] == req.generated
        assert {"prompt_tokens", "queue_wait_ms", "ttft_ms", "total_ms"} <= done.keys()


def test_a_failed_request_logs_its_error_and_id(caplog):
    model = FakeModel()
    scheduler = manual_scheduler(engine=make_engine(model))
    model.fail_decode_calls = 1
    req, sink = request("hello", 5)
    scheduler.submit(req)
    with caplog.at_level(logging.INFO, logger="sasta_ollama.scheduler"):
        run_turns(scheduler, [sink])
    failed = [r.fields for r in caplog.records if r.getMessage() == "request failed"]
    assert [(f["request_id"], f["error"]) for f in failed] == [(req.id, "inference_failed")]
