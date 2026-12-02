from calipers.validate.mutation import CODE_MUTANTS, ROOT, _answer_mutants


def test_every_code_mutant_applies_exactly_once():
    for m in CODE_MUTANTS:
        assert (ROOT / m.path).read_text().count(m.old) == 1, m.mid


def test_answer_mutants_are_all_wrong():
    rec = {"answer": 516.4, "tolerance_abs": 35.0, "answer_type": "number", "family": "F4",
           "truth": {"qt_ms": 400.0}, "naive_answer": None}
    kinds = dict(_answer_mutants(rec))
    assert set(kinds) >= {"plus_2tol", "minus_2tol", "double", "half", "sign_flip", "raw_qt"}
    assert all(abs(v - 516.4) > 35.0 for v in kinds.values())
    assert dict(_answer_mutants({"answer": "yes", "answer_type": "label", "family": "F5"})) == {"flipped_label": "no"}
    assert dict(_answer_mutants({"answer": 0, "answer_type": "integer", "family": "F7"})) == {"plus_one": 1}
