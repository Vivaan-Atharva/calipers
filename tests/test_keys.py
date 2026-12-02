import os

from calipers import keys


def test_set_and_load_keys(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    answers = iter(['"AQ.Ab8RN6JywhTw4HqaKzXXXXXXXX"', "gsk_abcdefghijklmnopqrstuvwxyz", "short", ""])
    keys.set_keys(env, ask=lambda _p: next(answers), say=lambda *a: None)
    got = keys.read_env(env)
    assert got == {"GEMINI_API_KEY": "AQ.Ab8RN6JywhTw4HqaKzXXXXXXXX", "GROQ_API_KEY": "gsk_abcdefghijklmnopqrstuvwxyz"}
    assert (env.stat().st_mode & 0o777) == 0o600
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "from-shell")
    keys.load_env(env)
    assert os.environ["GEMINI_API_KEY"].startswith("AQ.") and os.environ["GROQ_API_KEY"] == "from-shell"


def test_reads_export_and_quoted_lines(tmp_path):
    env = tmp_path / ".env"
    env.write_text('export GROQ_API_KEY="gsk_x"\n# comment\nOPENROUTER_API_KEY=\'sk-or-y\'\n')
    assert keys.read_env(env) == {"GROQ_API_KEY": "gsk_x", "OPENROUTER_API_KEY": "sk-or-y"}
