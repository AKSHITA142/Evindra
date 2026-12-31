"""Small functions that every step uses."""

import json
from datetime import datetime, timezone


def short(value, limit=350):
    if not isinstance(value, str):
        return ""
    return " ".join("".join(c if c.isprintable() else " " for c in value).split())[:limit]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record(events, action, **details):
    events.append({"time_utc": utc_now(), "action": action, **details})


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
