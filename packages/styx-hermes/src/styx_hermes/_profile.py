"""Hermes profile and credential resolution without process-global rebinding."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def profile_key(hermes_home: str | None = None) -> str | None:
    from hermes_constants import get_hermes_home, get_hermes_home_override
    from agent.secret_scope import is_multiplex_active

    if hermes_home is not None:
        return str(Path(hermes_home).expanduser().resolve())
    if is_multiplex_active() and not get_hermes_home_override():
        return None
    return str(get_hermes_home().resolve())


def profile_value(name: str, default: str | None = None) -> str | None:
    """Use Hermes' secret scope; an unscoped multiplexed read must fail closed."""
    try:
        from agent.secret_scope import get_secret
    except ModuleNotFoundError as exc:
        # The HTTP client is also usable outside a Hermes process.
        if exc.name not in {"agent", "agent.secret_scope"}:
            raise
        return os.environ.get(name, default)
    return get_secret(name, default)


def profile_config(hermes_home: str | None = None) -> dict[str, Any]:
    key = profile_key(hermes_home)
    if key is None:
        return {}
    try:
        value = json.loads((Path(key) / "styx.json").read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}
