"""Live data provider: fast-changing numbers must never come from documents.

Documents are indexed snapshots; a price, rate or balance in them is stale the day
after indexing.  ``get_live_data(key)`` reads the value from a source configured in
``live_sources.yaml`` instead, and always returns *when* the value was observed.

Config (YAML)::

    sources:
      demo_fund_price:
        type: file                     # local JSON file (path relative to this config file)
        path: live/fund_quotes.json
        json_path: funds.DEMO.price    # dotted path; list items as items[0]
        as_of_path: funds.DEMO.as_of   # optional; default = file modification time
      other:
        type: http_json                # GET a URL that returns JSON
        url: https://example.com/api/rate
        json_path: data.rate
        as_of_path: data.updated       # optional; default = time of the request
        headers: {Accept: application/json}
        timeout: 10

Result: ``{key, value, as_of, source}``.  Errors come back as ``{key, error}``.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
from pathlib import Path

import requests
import yaml

DEFAULT_CONFIG = "live_sources.yaml"
_PART_RE = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def extract_json_path(data, path: str):
    """Walk ``a.b[0].c`` through nested dicts/lists. Raises KeyError if a step is missing."""
    cur = data
    for m in _PART_RE.finditer(path or ""):
        key, idx = m.group(1), m.group(2)
        try:
            cur = cur[int(idx)] if idx is not None else cur[key]
        except (KeyError, IndexError, TypeError) as exc:
            raise KeyError(f"json path {path!r}: no {key if idx is None else '[' + idx + ']'}") from exc
    return cur


def load_sources(config_path: str | Path | None = None) -> tuple[dict, Path]:
    path = Path(config_path or os.environ.get("DOCSRAG_LIVE_SOURCES") or DEFAULT_CONFIG)
    if not path.exists():
        raise FileNotFoundError(f"live sources config not found: {path} (copy examples/live_sources.example.yaml)")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return cfg.get("sources", {}), path


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_file(spec: dict, base: Path) -> tuple[object, str, str]:
    import json

    p = Path(spec["path"])
    p = p if p.is_absolute() else base / p
    data = json.loads(p.read_text(encoding="utf-8"))
    mtime = _dt.datetime.fromtimestamp(p.stat().st_mtime, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return data, mtime, str(p)


def _read_http(spec: dict) -> tuple[object, str, str]:
    resp = requests.get(spec["url"], headers=spec.get("headers"), timeout=spec.get("timeout", 10))
    resp.raise_for_status()
    return resp.json(), _now(), spec["url"]


def get_live_data(key: str, config_path: str | Path | None = None) -> dict:
    try:
        sources, cfg_path = load_sources(config_path)
    except FileNotFoundError as exc:
        return {"key": key, "error": str(exc)}
    spec = sources.get(key)
    if spec is None:
        return {"key": key, "error": f"unknown key {key!r}", "available_keys": sorted(sources)}
    try:
        kind = spec.get("type")
        if kind == "file":
            data, default_as_of, origin = _read_file(spec, cfg_path.resolve().parent)
        elif kind == "http_json":
            data, default_as_of, origin = _read_http(spec)
        else:
            return {"key": key, "error": f"unsupported source type {kind!r} (use file or http_json)"}
        value = extract_json_path(data, spec["json_path"]) if spec.get("json_path") else data
        as_of = default_as_of
        if spec.get("as_of_path"):
            as_of = str(extract_json_path(data, spec["as_of_path"]))
    except Exception as exc:  # network, JSON or path problems: report, never crash the server
        return {"key": key, "error": f"{type(exc).__name__}: {exc}"}
    return {"key": key, "value": value, "as_of": as_of, "source": origin}
