"""Difficulty dial: axes, paired sweep, logistic fit, targets, report section."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from calipers.dial.axes import AXES, apply, pos_of, value_at
from calipers.dial.fit import fit_dial, fit_logistic
from calipers.gen import families


@pytest.mark.parametrize("name", list(AXES))
def test_value_pos_inverse(name):
    ax = AXES[name]
    for p in np.linspace(0, 1, 11):
        assert pos_of(ax, value_at(ax, p)) == pytest.approx(p, abs=1e-9)
    assert value_at(ax, 0) == ax.levels[0] and value_at(ax, 1) == ax.levels[-1]


def test_apply_changes_only_the_knob():
    spec = families.sample_spec("F2", 7, 0)
    for name, field in (("noise", "noise_mv"), ("p_amp", "p_amp_mv")):
        new = apply(name, spec, 0.033)
        a, b = spec.params.to_dict(), new.params.to_dict()
        assert b[field] == 0.033
        assert {k for k in a if a[k] != b[k]} <= {field}
        assert new.family == spec.family and new.seed == spec.seed


def test_avb_margin_keeps_side_and_margin():
    for seed in range(20):
        spec = families.sample_spec("F5", seed, 0)
        new = apply("avb_margin", spec, 52.0)
        assert abs(new.params.pr_ms - 200) == pytest.approx(52.0)
        assert (new.params.pr_ms > 200) == (spec.params.pr_ms > 200)
        assert new.params.pr_ms - new.params.p_dur_ms >= 40.0 - 1e-9


def test_fit_recovers_simulated_curve():
    rng = np.random.default_rng(0)
    x = np.repeat(np.linspace(0, 1, 5), 400)
    y = rng.random(x.size) < 1 / (1 + np.exp(-(2.0 - 4.0 * x)))
    a, b = fit_logistic(x, y.astype(float))
    assert a == pytest.approx(2.0, abs=0.25) and b == pytest.approx(-4.0, abs=0.4)


def _fake(axis="noise", n_strips=6, curve=(3.0, -5.0), model="m", seed=0):
    ax = AXES[axis]
    rng = np.random.default_rng(seed)
    tasks, rows = {}, []
    for s in range(n_strips):
        for li, v in enumerate(ax.levels):
            tid = f"{axis}-L{li}-{s}"
            pos = li / (len(ax.levels) - 1)
            tasks[tid] = {"task_id": tid, "seed": 1000 + s, "family": ax.family, "dial_axis": axis,
                          "dial_value": v, "dial_pos": pos, "answer": 1.0, "answer_type": "number",
                          "tolerance_abs": 0.1}
            p = 1 / (1 + math.exp(-(curve[0] + curve[1] * pos)))
            for r in range(10):
                rows.append({"model": model, "task_id": tid, "run_idx": r, "status": "ok",
                             "correct": bool(rng.random() < p), "parsed": "1"})
    return pd.DataFrame(rows), tasks


def test_fit_dial_targets_and_statuses():
    resp, tasks = _fake(curve=(3.0, -5.0))
    fit = fit_dial(resp, tasks, n_boot=60)
    m = fit["axes"]["noise"]["models"]["m"]
    assert m["trend"] == "harder"
    t50 = m["targets"]["0.5"]
    assert t50["status"] == "ok"
    assert t50["pos"] == pytest.approx(0.6, abs=0.12)          # true 50 % point: 3/5
    lo, hi = t50["value_ci"]
    assert lo <= t50["value"] <= hi
    # a model that is always right never reaches 30 %
    resp2, tasks2 = _fake(curve=(6.0, 0.0), model="ace")
    t30 = fit_dial(resp2, tasks2, n_boot=30)["axes"]["noise"]["models"]["ace"]["targets"]["0.3"]
    assert t30["status"].startswith("never")


def test_errors_and_truncations_are_not_graded():
    resp, tasks = _fake(n_strips=3)
    resp.loc[resp.index[:50], "status"] = "error"
    fit = fit_dial(resp, tasks, n_boot=20)
    assert fit["axes"]["noise"]["models"]["m"]["n_runs"] == len(resp) - 50


def test_small_sweep_is_paired_and_reproducible(tmp_path):
    from calipers.dial.sweep import build_sweep
    from calipers.gen.task import compare_manifests
    a, b = tmp_path / "a", tmp_path / "b"
    f = build_sweep(a, ["p_amp"], n_per_level=1, log=lambda *x: None)
    build_sweep(b, ["p_amp"], n_per_level=1, log=lambda *x: None)
    assert compare_manifests(a / "manifest.sha256", b / "manifest.sha256") == []
    recs = [json.loads(l) for l in (a / "tasks.jsonl").read_text().splitlines()]
    assert len(recs) == len(AXES["p_amp"].levels)
    assert len({r["seed"] for r in recs}) == 1                    # one strip, every level
    assert sorted(r["dial_value"] for r in recs) == sorted(AXES["p_amp"].levels)
    assert all(c["ok"] for r in recs for c in r["checks"])
    assert f["dial"]["p_amp"]["accepted_seeds"] == 1


def test_report_has_dial_section(tmp_path):
    from calipers.report.build import build_report
    resp, tasks = _fake(n_strips=3)
    resp["question_type"] = "F2"
    resp["ref_answer"] = 1.0
    (tmp_path / "res").mkdir()
    resp.to_csv(tmp_path / "res" / "responses.csv", index=False)
    (tmp_path / "t").mkdir()
    with open(tmp_path / "t" / "tasks.jsonl", "w") as fh:
        for t in tasks.values():
            fh.write(json.dumps({**t, "image": "x.png", "question": "q", "unit": "ms", "labels": []}) + "\n")
    out = build_report(tmp_path / "res", tmp_path / "t", tmp_path / "r.html")
    html = out.read_text()
    assert "Difficulty dial" in html and "Trace noise" in html and "http" not in html.split("<body")[1].replace("http-equiv", "")
