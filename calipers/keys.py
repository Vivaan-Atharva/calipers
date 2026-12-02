"""API keys without shell quoting: `calipers keys` asks for each key (hidden input) and saves
them to .env in the project root (owner-only permissions, git- and docker-ignored). Every
calipers command loads .env automatically; variables already set in the shell win.
"""
from __future__ import annotations

import getpass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"

KEYS = [
    ("GEMINI_API_KEY", "Gemini (aistudio.google.com/apikey; starts with AQ. or AIza)"),
    ("GROQ_API_KEY", "Groq (console.groq.com -> API Keys; starts with gsk_)"),
    ("OPENROUTER_API_KEY", "OpenRouter (openrouter.ai -> Keys; starts with sk-or-)"),
    ("GEMINI_API_KEY_2", "second Gemini key from a teammate's own account (optional)"),
]


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
    return out


def load_env(path: Path = ENV_FILE) -> int:
    """Put .env values into os.environ unless already set. Returns how many were loaded."""
    n = 0
    for k, v in read_env(path).items():
        if v and not os.environ.get(k):
            os.environ[k] = v
            n += 1
    return n


def _mask(v: str) -> str:
    return f"{v[:6]}… ({len(v)} chars)" if v else "not set"


def _clean(v: str) -> str:
    # tolerate a pasted key wrapped in quotes or with stray spaces / "KEY=" prefix
    v = v.strip().strip('"').strip("'").strip()
    if "=" in v and v.split("=", 1)[0].isupper():
        v = v.split("=", 1)[1].strip().strip('"').strip("'")
    return v


def set_keys(path: Path = ENV_FILE, ask=getpass.getpass, say=print) -> dict[str, str]:
    cur = read_env(path)
    say("Paste each key and press Enter (input is hidden). Press Enter alone to keep the current value.\n")
    for k, label in KEYS:
        say(f"{k}: {label}\n  current: {_mask(cur.get(k, ''))}")
        v = _clean(ask("  new value: "))
        if v:
            if " " in v or len(v) < 20:
                say(f"  ! that does not look like a key ({len(v)} chars); not saved")
                continue
            cur[k] = v
    path.write_text("".join(f"{k}={v}\n" for k, v in cur.items() if v), encoding="utf-8")
    os.chmod(path, 0o600)
    say(f"\nsaved {path} (only you can read it; never committed)")
    show(path, say)
    return cur


def show(path: Path = ENV_FILE, say=print) -> None:
    cur = read_env(path)
    for k, _label in KEYS:
        say(f"  {k:<20} {_mask(cur.get(k, ''))}")
