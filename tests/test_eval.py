"""Offline tests for calipers.eval (httpx.MockTransport; no keys, no network)."""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone

import httpx
import pytest

from calipers.types import Question
from calipers.eval import run as runmod
from calipers.eval.adapters import load_registry, make_adapter, resolve_models
from calipers.eval.adapters.base import (DAILY, RATE, TRANSIENT, AUTH, FATAL, UNAVAILABLE,
                                         HTTPResult, QuotaExhausted, split_think)
from calipers.eval.adapters.ollama import normalise_host
from calipers.eval.parse import parse_answer
from calipers.eval.prompt import INSTRUCTION, build_prompt
from calipers.eval.scheduler import (Budget, TokenBucket, cache_key, call_with_retry,
                                     next_quota_reset, plan_items, quota_day)

QN = Question("F2", "What is the PR interval?", 160.0, "number", "ms", 20.0)
QBPM = Question("F1", "What is the ventricular rate?", 75.0, "number", "bpm", 7.0)
QST = Question("F6", "ST deviation at J+60 ms (signed)?", -1.5, "number", "mm", 0.5)
QI = Question("F7", "How many premature beats?", 2, "integer", "beats", 0.0)
QL = Question("F5", "PR > 200 ms means first-degree AV block. Present?", "yes", "label", "",
              0.0, ("yes", "no"))
PNG = b"\x89PNG\r\n\x1a\nfake-image-bytes"

# ---------------------------------------------------------------- parser (>= 40 cases)
PARSER_CASES = [
    (QN, "Working...\nANSWER: 160", 160.0),
    (QN, "ANSWER: 160 ms", 160.0),
    (QN, "answer: 160ms", 160.0),
    (QN, "**ANSWER:** 160 ms", 160.0),
    (QN, "**ANSWER: 160 ms**", 160.0),
    (QN, "`ANSWER: 160`", 160.0),
    (QN, "Answer - 160", 160.0),
    (QN, "Final Answer: 160 ms", 160.0),
    (QN, "ANSWER: approximately 160 ms", 160.0),
    (QN, "ANSWER: ~160 ms", 160.0),
    (QN, "ANSWER: 0.16 s", 160.0),
    (QN, "ANSWER: 160 ms (4 small boxes)", 160.0),
    (QN, "ANSWER: 1,200 ms", 1200.0),
    (QN, "ANSWER: 160.", 160.0),
    (QN, "ANSWER: 150-170 ms", None),
    (QN, "ANSWER: 150 to 170 ms", None),
    (QN, "ANSWER: 4 mm", None),
    (QN, "The PR interval is 160 ms.", None),
    (QN, "", None),
    (QN, "ANSWER: <value>", None),
    (QN, "ANSWER: 120\nlater I re-checked\nANSWER: 160", 160.0),
    (QN, "ANSWER: 160\nFormat reminder: ANSWER: <value>", 160.0),
    (QN, "**ANSWER:**\n\n160", 160.0),
    (QN, "<think>ANSWER: 999</think>\nANSWER: 160", 160.0),
    (QN, "ANSWER: $\\boxed{160 \\text{ ms}}$", 160.0),
    (QN, "ANSWER: unable to determine", None),
    (QN, "ANSWER: 160, 180", None),
    (QN, "ANSWER: 1,5", None),
    (QN, "QTc ANSWER: 160", None),
    (QBPM, "ANSWER: 75 bpm", 75.0),
    (QBPM, "ANSWER: 75 beats per minute", 75.0),
    (QBPM, "ANSWER: 70–80 bpm", None),
    (QBPM, "ANSWER: 75 ± 3 bpm", 75.0),
    (Question("F4", "QTc?", 440.0, "number", "ms", 35.0),
     "ANSWER: QTc = 400/√0.8 = 447 ms", 447.0),
    (QST, "ANSWER: -1.5 mm", -1.5),
    (QST, "ANSWER: −1.5 mm", -1.5),
    (QST, "ANSWER: +1.5", 1.5),
    (QST, "ANSWER: 1.5 mm depression", -1.5),
    (QST, "ANSWER: 1.5 mm elevation", 1.5),
    (QST, "ANSWER: .5 mm", 0.5),
    (QST, "ANSWER: 0.15 mV", None),
    (QI, "ANSWER: 2", 2),
    (QI, "ANSWER: 2 PVCs", 2),
    (QI, "ANSWER: two", 2),
    (QI, "ANSWER: none", 0),
    (QI, "ANSWER: 2.0", 2),
    (QI, "ANSWER: 2.5", None),
    (QI, "ANSWER: 2 beats (beats 3 and 7)", 2),
    (QL, "ANSWER: Yes.", "yes"),
    (QL, "ANSWER: YES", "yes"),
    (QL, "ANSWER: **yes**", "yes"),
    (QL, "ANSWER: no, it does not", "no"),
    (QL, "ANSWER: No - PR is 180 ms", "no"),
    (QL, "ANSWER: Not present", "no"),
    (QL, "ANSWER: Present", "yes"),
    (QL, "ANSWER: absent", "no"),
    (QL, "ANSWER: yes/no", None),
    (QL, "ANSWER: maybe", None),
    (QL, "Yes, first-degree block is present.", None),
]


@pytest.mark.parametrize("q,text,expected", PARSER_CASES)
def test_parse_answer(q, text, expected):
    got = parse_answer(text, q)
    if isinstance(expected, float):
        assert isinstance(got, float) and got == pytest.approx(expected)
    else:
        assert got == expected and type(got) is type(expected)


def test_parser_case_count():
    assert len(PARSER_CASES) >= 40


# ---------------------------------------------------------------- prompt
def test_prompt_format_and_hints():
    p = build_prompt(QN)
    assert p.startswith(QN.text) and INSTRUCTION in p
    assert p.endswith("ANSWER: <value>\n(<value> in ms, number only)")
    assert build_prompt(QL).endswith("(ANSWER: yes or no)")
    assert "whole number of beats" in build_prompt(QI)
    assert build_prompt(QN, with_image=False) == p


def test_prompt_no_leakage():
    q2 = Question(QN.family, QN.text, 987.0, QN.answer_type, QN.unit, 55.0)
    assert build_prompt(q2) == build_prompt(QN)
    assert "987" not in build_prompt(q2)


# ---------------------------------------------------------------- registry + payloads
@pytest.fixture
def reg():
    return load_registry()


def test_registry(reg):
    assert reg["g38"].model_id == "gemini-3.8-flash"
    assert reg["g38"].key_envs == ["GEMINI_API_KEY", "GEMINI_API_KEY_2"]
    assert reg["nemo"].model_id == "nvidia/nemotron-3.5-super-vl:free"
    assert [c.key for c in resolve_models(["scout"], reg, log=lambda s: None)] == ["gq27"]
    with pytest.raises(ValueError):
        resolve_models(["haiku"], reg)
    with pytest.raises(NotImplementedError):
        make_adapter(reg["haiku"]).call(PNG, "x")


def test_gemini_payload(reg):
    ad = make_adapter(reg["g38"], env={})
    pl = ad.build_payload(PNG, "Q")
    parts = pl["contents"][0]["parts"]
    assert parts[0]["inline_data"]["mime_type"] == "image/png"
    assert parts[0]["media_resolution"] == {"level": "MEDIA_RESOLUTION_HIGH"}
    assert parts[1] == {"text": "Q"}
    gc = pl["generationConfig"]
    assert gc["thinkingConfig"] == {"thinkingLevel": "high"}
    assert gc["maxOutputTokens"] == 65536 and "temperature" not in gc
    assert ad.endpoint().endswith("/v1beta/models/gemini-3.8-flash:generateContent")
    assert ad.request_headers("K")["x-goog-api-key"] == "K"
    assert len(ad.build_payload(None, "Q")["contents"][0]["parts"]) == 1


def test_openai_compat_payloads(reg):
    g = make_adapter(reg["gq27"], env={}).build_payload(PNG, "Q")
    c = g["messages"][0]["content"]
    assert c[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert c[1] == {"type": "text", "text": "Q"}
    assert g["temperature"] == 0 and g["max_completion_tokens"] == 5000
    assert g["reasoning_effort"] == "none" and "reasoning_format" not in g
    o = make_adapter(reg["nemo"], env={}).build_payload(None, "Q")
    assert o["messages"][0]["content"] == [{"type": "text", "text": "Q"}]
    assert o["max_tokens"] == 16384 and o["reasoning"] == {"enabled": True}


def test_ollama_payload_and_host(reg):
    ad = make_adapter(reg["qwen"], env={"OLLAMA_HOST": "host.docker.internal:11434"})
    assert ad.endpoint() == "http://host.docker.internal:11434/api/chat"
    pl = ad.build_payload(PNG, "Q")
    assert pl["messages"][0]["images"] and pl["options"] == {"temperature": 0, "num_predict": 8192}
    assert "think" not in pl and pl["stream"] is False
    assert normalise_host(None) == "http://localhost:11434"
    assert normalise_host("0.0.0.0") == "http://localhost:11434"


def _res(status, body=None, headers=None, text=None, err=""):
    return HTTPResult(status, headers or {}, body, text if text is not None else json.dumps(body),
                      0.1, err)


def test_gemini_parse_and_classify(reg):
    ad = make_adapter(reg["g38"], env={})
    body = {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True},
                                                  {"text": "ANSWER: 160"}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"totalTokenCount": 900, "thoughtsTokenCount": 500}}
    r = ad.parse_success(_res(200, body))
    assert r.text == "ANSWER: 160" and r.finish_reason == "stop"
    body["candidates"][0]["finishReason"] = "MAX_TOKENS"
    assert ad.parse_success(_res(200, body)).finish_reason == "length"
    body["candidates"][0]["finishReason"] = "SAFETY"
    assert ad.parse_success(_res(200, body)).finish_reason == "other"
    blocked = ad.parse_success(_res(200, {"promptFeedback": {"blockReason": "SAFETY"}}))
    assert blocked.finish_reason == "other" and "blocked" in blocked.error
    daily = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1s"}]}}
    assert ad.classify(_res(429, daily)).kind == DAILY
    minute = {"error": {"code": 429, "message": "quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "23s"}]}}
    c = ad.classify(_res(429, minute))
    assert c.kind == RATE and c.retry_after_s == 23
    assert ad.classify(_res(503, {"error": {"message": "overloaded"}})).kind == TRANSIENT
    bad = {"error": {"message": "API key not valid. Please pass a valid API key."}}
    assert ad.classify(_res(400, bad)).kind == AUTH
    assert ad.classify(_res(400, {"error": {"message": "bad level"}})).kind == FATAL


def test_openai_compat_parse_and_classify(reg):
    gq = make_adapter(reg["gq27"], env={})
    body = {"choices": [{"message": {"content": "<think>hmm</think>ANSWER: 75"},
                         "finish_reason": "length"}], "usage": {"total_tokens": 10}}
    r = gq.parse_success(_res(200, body))
    assert r.text == "ANSWER: 75" and r.finish_reason == "length"
    rpd = {"error": {"message": "Rate limit reached for model on requests per day (RPD): "
                                "Limit 1000, Used 1000. Please try again in 1m26.4s."}}
    c = gq.classify(_res(429, rpd))
    assert c.kind == DAILY and c.retry_after_s == pytest.approx(86.4)
    assert gq.classify(_res(429, {"error": {"message": "TPM"}}, {"retry-after": "7"})).retry_after_s == 7
    assert gq.classify(_res(413, {"error": {"message": "Request too large"}})).kind == FATAL
    nm = make_adapter(reg["nemo"], env={})
    in200 = {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}}
    assert nm.classify(_res(200, in200)).kind == DAILY
    assert nm.classify(_res(200, {"error": {"code": 502, "message": "down"}})).kind == TRANSIENT
    assert nm.classify(_res(429, {"error": {"message": "slow down"}})).kind == RATE
    ok = {"choices": [{"message": {"content": "ANSWER: 1", "reasoning": "..."},
                       "finish_reason": "stop"}]}
    assert nm.classify(_res(200, ok)).kind == "ok"
    assert nm.parse_success(_res(200, ok)).finish_reason == "stop"


def test_ollama_parse_and_classify(reg):
    ad = make_adapter(reg["qwen"], env={})
    body = {"message": {"content": "ANSWER: 2", "thinking": "count beats"},
            "done": True, "done_reason": "stop", "eval_count": 5, "prompt_eval_count": 7}
    r = ad.parse_success(_res(200, body))
    assert r.text == "ANSWER: 2" and r.finish_reason == "stop" and "thinking" in r.raw["message"]
    body["done_reason"] = "length"
    assert ad.parse_success(_res(200, body)).finish_reason == "length"
    assert ad.classify(_res(0, None, text="", err="connect: refused")).kind == UNAVAILABLE
    assert ad.classify(_res(404, {"error": "model not found"})).kind == FATAL
    assert split_think("<think>a</think>b") == ("b", "a")


# ---------------------------------------------------------------- scheduler pieces
class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def test_token_bucket():
    clk = FakeClock()
    tb = TokenBucket(5, clock=clk, sleep=clk.sleep)  # one per 12 s
    assert tb.acquire() == 0
    assert tb.acquire() == pytest.approx(12)
    clk.t += 30
    assert tb.acquire() == 0


def test_quota_day_pacific_boundary():
    # 2026-11-27 13:29 IST = 07:59 UTC -> still 26 Nov in Los Angeles; 13:31 IST -> 27 Nov
    assert quota_day(datetime(2026, 11, 27, 7, 59, tzinfo=timezone.utc),
                     "America/Los_Angeles") == "2026-11-26"
    assert quota_day(datetime(2026, 11, 27, 8, 1, tzinfo=timezone.utc),
                     "America/Los_Angeles") == "2026-11-27"
    assert quota_day(datetime(2026, 11, 27, 8, 1, tzinfo=timezone.utc), "UTC") == "2026-11-27"
    assert next_quota_reset(datetime(2026, 11, 27, 9, 0, tzinfo=timezone.utc),
                            "America/Los_Angeles") == datetime(2026, 11, 28, 8, 0,
                                                               tzinfo=timezone.utc)


def test_budget_persistence(tmp_path):
    b = Budget(tmp_path / "budget.json")
    b.reserve("m", "S#1", "2026-11-27")
    b.reserve("m", "S#1", "2026-11-27")
    b.release("m", "S#1", "2026-11-27")
    b.add_tokens("m", "S#1", "2026-11-27", 50)
    b2 = Budget(tmp_path / "budget.json")
    assert b2.get("m", "S#1", "2026-11-27")["used"] == 1
    assert b2.available("m", "S#1", "2026-11-27", 1, None, 0)[0] is False
    assert b2.available("m", "S#1", "2026-11-28", 1, None, 0)[0] is True
    assert b2.available("m", "S#1", "2026-11-27", None, 100, 60)[0] is False


def test_cache_key_and_order():
    k = cache_key("gemini", "m", {"a": 1}, "p", "abc", 0)
    assert k != cache_key("gemini", "m", {"a": 1}, "p", "abc", 1)
    assert k != cache_key("gemini", "m", {"a": 2}, "p", "abc", 0)
    assert cache_key("gemini", "m", {}, "p", None, 0) != cache_key("gemini", "m", {}, "p", "x", 0)
    assert plan_items(["a", "b"], 2, "depth") == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    assert plan_items(["a", "b"], 2, "breadth") == [("a", 0), ("b", 0), ("a", 1), ("b", 1)]


def _gem_ok(text="ANSWER: 160", fr="STOP"):
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]},
                                                     "finishReason": fr}],
                                     "usageMetadata": {"totalTokenCount": 10}})


def test_retry_honours_retry_after(reg):
    seq = [httpx.Response(503, json={"error": {"message": "busy"}}, headers={"Retry-After": "4"}),
           httpx.Response(500, json={"error": {"message": "x"}}), _gem_ok()]
    client = httpx.Client(transport=httpx.MockTransport(lambda req: seq.pop(0)))
    ad = make_adapter(reg["g35l"], client=client, env={})
    sleeps = []
    reply, attempts = call_with_retry(ad, PNG, "p", "K", sleep=sleeps.append)
    assert attempts == 3 and reply.finish_reason == "stop"
    assert sleeps[0] >= 4


def test_retry_gives_up_after_five(reg):
    calls = []

    def h(req):
        calls.append(1)
        return httpx.Response(503, json={"error": {"message": "busy"}})
    ad = make_adapter(reg["g35l"], client=httpx.Client(transport=httpx.MockTransport(h)), env={})
    reply, attempts = call_with_retry(ad, PNG, "p", "K", sleep=lambda s: None)
    assert len(calls) == 5 and attempts == 5 and reply.finish_reason == "error"


def test_daily_429_raises_without_retry(reg):
    body = {"error": {"code": 429, "message": "q", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}
    calls = []

    def h(req):
        calls.append(1)
        return httpx.Response(429, json=body)
    ad = make_adapter(reg["g38"], client=httpx.Client(transport=httpx.MockTransport(h)), env={})
    with pytest.raises(QuotaExhausted):
        call_with_retry(ad, PNG, "p", "K", sleep=lambda s: None)
    assert len(calls) == 1


# ---------------------------------------------------------------- end to end
@pytest.fixture
def taskset(tmp_path):
    d = tmp_path / "tasks"
    (d / "images").mkdir(parents=True)
    recs = []
    for i, (q, a) in enumerate([(QN, 160.0), (QL, "yes")]):
        (d / "images" / f"t{i}.png").write_bytes(PNG + bytes([i]))
        recs.append({"task_id": f"t{i}", "seed": i, "family": q.family, "difficulty": 1,
                     "image": f"images/t{i}.png", "question": q.text, "answer": a,
                     "answer_type": q.answer_type, "unit": q.unit,
                     "tolerance_abs": q.tolerance_abs, "labels": list(q.labels)})
    (d / "tasks.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return d / "tasks.jsonl"


class Router:
    """Mock provider endpoints; counts calls per host."""

    def __init__(self, gemini=None):
        self.calls = []
        self.gemini = gemini or (lambda req, n: _gem_ok(self._ans(req)))

    @staticmethod
    def _ans(req):
        return "ANSWER: yes" if b"Present?" in req.content else "Working.\nANSWER: 165 ms"

    def __call__(self, req: httpx.Request):
        self.calls.append(req)
        host = req.url.host
        if host == "generativelanguage.googleapis.com":
            return self.gemini(req, len(self.calls))
        if host == "api.groq.com":
            return httpx.Response(200, json={"choices": [{"message": {
                "content": self._ans(req)}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 100}})
        if host == "localhost":
            return httpx.Response(200, json={"message": {"content": self._ans(req)},
                                             "done": True, "done_reason": "length"})
        return httpx.Response(404, json={"error": {"message": "unexpected host"}})


ENV = {"GEMINI_API_KEY": "k1", "GEMINI_API_KEY_2": "k2", "GROQ_API_KEY": "g"}


def _run(taskset, out, router, models, runs=2, **kw):
    client = httpx.Client(transport=httpx.MockTransport(router))
    return runmod.run_eval(taskset, out, models, runs, client=client, env=ENV,
                           sleep=lambda s: None, parallel=False, log=lambda s: None, **kw)


def test_end_to_end_resume(taskset, tmp_path, monkeypatch):
    monkeypatch.setattr(runmod, "load_grader", lambda: runmod.fallback_is_correct)
    out = tmp_path / "res"
    r = Router()
    _run(taskset, out, r, ["g35l", "gq27", "qwen"])
    assert len(r.calls) == 12
    with (out / "responses.csv").open() as f:
        rd = csv.DictReader(f)
        assert rd.fieldnames == runmod.CSV_COLUMNS
        rows = list(rd)
    assert len(rows) == 12
    gem = [x for x in rows if x["model"] == "gemini-3.5-flash-lite"]
    assert {(x["task_id"], x["status"], x["parsed"], x["correct"]) for x in gem} == {
        ("t0", "ok", "165", "1"), ("t1", "ok", "yes", "1")}
    qw = [x for x in rows if x["model"] == "qwen3-vl:8b"]
    assert all(x["status"] == "truncated" and x["correct"] == "" for x in qw)
    assert len(list((out / "raw").glob("*.json"))) == 12
    cfg = json.loads((out / "run_config.json").read_text())
    assert "not sent" in cfg["models"]["gemini-3.5-flash-lite"]["settings"]["temperature"]
    assert cfg["determinism"]["gemini-3.5-flash-lite"]["identical_text_share"] == 1.0
    raw = json.loads(next((out / "raw").glob("*.json")).read_text())
    assert "k1" not in json.dumps(raw) and "k2" not in json.dumps(raw)
    # resume: zero new calls
    r2 = Router()
    _run(taskset, out, r2, ["g35l", "gq27", "qwen"])
    assert r2.calls == []
    # more runs: only the new run_idx is called
    r3 = Router()
    _run(taskset, out, r3, ["g35l"], runs=3)
    assert len(r3.calls) == 2


def test_key_rotation_and_budget_stop(taskset, tmp_path):
    daily = {"error": {"code": 429, "message": "q", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}
    keys_seen = []

    def gem(req, n):
        k = req.headers["x-goog-api-key"]
        keys_seen.append(k)
        if k == "k1":
            return httpx.Response(429, json=daily)
        if keys_seen.count("k2") > 2:
            return httpx.Response(429, json=daily)
        return _gem_ok()
    out = tmp_path / "res"
    res = _run(taskset, out, Router(gemini=gem), ["g38"], runs=3)
    s = res["summaries"]["gemini-3.8-flash"]
    assert s["called"] == 2 and s["remaining"] == 4
    assert "exhausted" in s["stopped_reason"]
    assert keys_seen[0] == "k1" and "k2" in keys_seen
    b = json.loads((out / "budget.json").read_text())["entries"]
    assert any(v["exhausted"] for v in b.values())
    # next invocation on the same quota day: no calls at all
    r = Router(gemini=gem)
    _run(taskset, out, r, ["g38"], runs=3)
    assert r.calls == []


def test_local_rpd_guard(taskset, tmp_path):
    out = tmp_path / "res"
    reg = tmp_path / "models.yaml"
    import yaml
    data = yaml.safe_load(open(runmod.Path(runmod.__file__).parent / "models.yaml"))
    data["models"]["g38"]["rpd"] = 1
    reg.write_text(yaml.safe_dump(data))
    r = Router()
    res = _run(taskset, out, r, ["g38"], runs=2, registry_path=reg)
    assert len(r.calls) == 2  # one per key slot
    assert res["summaries"]["gemini-3.8-flash"]["remaining"] == 2


def test_dry_run_makes_no_calls(taskset, tmp_path, capsys):
    r = Router()
    res = _run(taskset, tmp_path / "res", r, ["g38", "nemo"], runs=10, dry_run=True)
    assert r.calls == [] and res["dry_run"]
    outp = capsys.readouterr().out
    assert "gemini-3.8-flash" in outp and "missing env: OPENROUTER_API_KEY" in outp
    assert not (tmp_path / "res" / "raw").exists()


def test_text_only_sends_no_image(taskset, tmp_path):
    r = Router()
    _run(taskset, tmp_path / "txt", r, ["g35l"], runs=1, text_only=True)
    body = json.loads(r.calls[0].content)
    assert all("inline_data" not in p for p in body["contents"][0]["parts"])
    with pytest.raises(ValueError):
        _run(taskset, tmp_path / "txt", Router(), ["g35l"], runs=1)


def test_missing_key_stops_cleanly(taskset, tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(Router()))
    res = runmod.run_eval(taskset, tmp_path / "r", ["nemo"], 1, client=client, env={},
                          sleep=lambda s: None, parallel=False, log=lambda s: None)
    s = res["summaries"]["nemotron-3.5-super-vl"]
    assert s["remaining"] == 2 and "OPENROUTER_API_KEY" in s["stopped_reason"]


def test_ollama_unreachable_stops(taskset, tmp_path):
    def h(req):
        raise httpx.ConnectError("refused", request=req)
    client = httpx.Client(transport=httpx.MockTransport(h))
    res = runmod.run_eval(taskset, tmp_path / "r", ["qwen"], 1, client=client, env={},
                          sleep=lambda s: None, parallel=False, log=lambda s: None)
    assert "not reachable" in res["summaries"]["qwen3-vl:8b"]["stopped_reason"]


def test_parallel_threads(taskset, tmp_path):
    r = Router()
    client = httpx.Client(transport=httpx.MockTransport(r))
    runmod.run_eval(taskset, tmp_path / "p", ["g35l", "gq27"], 2, client=client, env=ENV,
                    sleep=lambda s: None, parallel=True, log=lambda s: None)
    assert len(r.calls) == 8


def test_grader_fallback_when_import_fails(monkeypatch):
    monkeypatch.setitem(sys.modules, "calipers.gen.families", None)
    g = runmod.load_grader()
    assert g is runmod.fallback_is_correct
    assert g(QN, 175.0) and not g(QN, 181.0)
    assert g(QI, 2) and not g(QI, 3) and g(QL, "yes") and not g(QL, "no")


def test_main_cli(taskset, tmp_path, capsys):
    assert runmod.main(["--tasks", str(taskset), "--out", str(tmp_path / "o"),
                        "--models", "g35l", "--runs", "3", "--dry-run", "--order", "breadth",
                        "--limit", "1"]) == 0
    assert "1 tasks x 3 runs, order=breadth" in capsys.readouterr().out


# Regression cases from the independent review (28 Nov).
@pytest.mark.parametrize("text,unit,atype,expected", [
    ("ANSWER: 0.29 mV ST depression", "mV", "number", -0.29),
    ("ANSWER: 2 mm (ST depression)", "mm", "number", -2.0),
    ("ANSWER: 1.5 mm (depressed)", "mm", "number", -1.5),
    ("ANSWER: - 2 mm", "mm", "number", -2.0),
    ("ANSWER: +2 mm elevation, no depression", "mm", "number", 2.0),
    ("ANSWER: 2 PVCs out of 8 beats", "beats", "integer", 2),
])
def test_review_regressions(text, unit, atype, expected):
    from calipers.eval.parse import parse_answer
    from calipers.types import Question
    q = Question("F6", "q", expected, atype, unit, 0.5 if atype == "number" else 0.0)
    assert parse_answer(text, q) == expected
