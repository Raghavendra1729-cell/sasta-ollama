import io
import json
import logging
import time

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from app.api.middleware import RequestContextMiddleware
from app.logging_setup import JsonFormatter, configure_logging, request_id_var


def make_client() -> TestClient:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/ping")
    def ping():
        return {"request_id": request_id_var.get()}

    @app.get("/health")
    def health():
        return {}

    @app.get("/slow-stream")
    def slow_stream():
        def chunks():
            for _ in range(3):
                time.sleep(0.05)
                yield "data: x\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream")

    @app.get("/boom")
    def boom():
        raise RuntimeError("boom")

    return TestClient(app)


def test_sent_request_id_is_echoed():
    response = make_client().get("/ping", headers={"X-Request-Id": "abc-123_x.y"})
    assert response.headers["X-Request-Id"] == "abc-123_x.y"
    assert response.json()["request_id"] == "abc-123_x.y"


def test_request_id_generated_when_missing():
    response = make_client().get("/ping")
    request_id = response.headers["X-Request-Id"]
    assert request_id.startswith("req_") and len(request_id) == 16


def test_invalid_request_id_is_replaced():
    for bad in ["has space", "x" * 65, "semi;colon"]:
        response = make_client().get("/ping", headers={"X-Request-Id": bad})
        assert response.headers["X-Request-Id"].startswith("req_")


def test_formatter_emits_json_with_request_id():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("test_json_formatter")
    logger.addHandler(handler)
    logger.propagate = False
    token = request_id_var.set("req_abc")
    try:
        try:
            raise ValueError("boom")
        except ValueError:
            logger.error("failed %s", "now", exc_info=True)
    finally:
        request_id_var.reset(token)
    entry = json.loads(stream.getvalue())
    assert entry["request_id"] == "req_abc"
    assert entry["msg"] == "failed now"
    assert entry["level"] == "ERROR"
    assert {"ts", "logger"} <= entry.keys()
    assert "ValueError: boom" in entry["exc_info"]


def test_access_log_duration_covers_the_whole_stream(caplog):
    with caplog.at_level(logging.INFO, logger="sasta_ollama.access"):
        make_client().get("/slow-stream")
    fields = [r.fields for r in caplog.records if r.name == "sasta_ollama.access"][0]
    assert fields["status"] == 200 and fields["path"] == "/slow-stream"
    assert fields["duration_ms"] >= 140


def test_what_the_page_asks_for_all_the_time_is_only_in_the_debug_log(caplog):
    client = make_client()
    with caplog.at_level(logging.DEBUG, logger="sasta_ollama.access"):
        client.get("/health")
        client.get("/v1/stats")
    levels = [r.levelname for r in caplog.records if r.name == "sasta_ollama.access"]
    assert levels == ["DEBUG", "INFO"], "a failed call has to stay visible"


def test_unhandled_error_is_500_with_request_id():
    client = TestClient(make_client().app, raise_server_exceptions=False)
    response = client.get("/boom", headers={"X-Request-Id": "keep-me"})
    assert response.status_code == 500
    assert response.headers["X-Request-Id"] == "keep-me"
    assert response.json()["error"]["type"] == "server_error"


def test_extra_log_fields_cannot_overwrite_core_keys():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("test_core_keys")
    logger.addHandler(handler)
    logger.propagate = False
    logger.warning("real", extra={"fields": {"msg": "fake", "level": "NOPE", "other": object()}})
    entry = json.loads(stream.getvalue())
    assert entry["msg"] == "real" and entry["level"] == "WARNING"
    assert "other" in entry


def test_logs_go_to_stdout(capsys):
    configure_logging("INFO")
    logging.getLogger("sasta_ollama.test").info("to stdout")
    captured = capsys.readouterr()
    assert "to stdout" in captured.out
    assert "to stdout" not in captured.err


def test_request_id_given_in_fields_is_kept_outside_a_request():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("test_gpu_thread_request_id")
    logger.addHandler(handler)
    logger.propagate = False
    logger.error("row failed", extra={"fields": {"request_id": "req_gpu"}})
    assert json.loads(stream.getvalue())["request_id"] == "req_gpu"
