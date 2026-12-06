"""
Which AI models the app offers, and what each one really runs on
==================================================================
Plain module, same split as scholarships.py / news.py. main.py only calls
public_list() (for GET /models) and resolve() (inside /chat).

The list lives in models.json, next to main.py in the repo. Edit it, push,
Render redeploys, and the app shows the new names / tiers. No app update.

    {
      "default": "sonora_lite",
      "models": [
        {"id": "sonora_lite",  "name": "Sonora 1.0 lite",  "description": "Fast and light",
         "free": true,  "model": "default"},
        {"id": "sonora_flash", "name": "Sonora 1.0 flash", "description": "Fast and balanced",
         "free": false, "model": "default"},
        {"id": "sonora_pro",   "name": "Sonora 1.1 pro",   "description": "Most capable",
         "free": false, "model": "default"}
      ]
    }

  id           short code the app sends to /chat. Pick it once and keep it:
               it is what a student's saved choice is stored under.
  name         shown in the app's AI Model screen.
  description  the small line under the name.
  free         true = free users may use it. Free users can only ever get
               these: /chat checks it here, so a modified app can't skip it.
  model        the real model this id runs on. "default" (or empty) means the
               OPENAI_MODEL set on Render (gpt-6-luna). To move Sonora 1.1 pro
               to another model later, put that model's name here.
  default      id everyone starts on, and what any unknown id falls back to.
               It must be a free model (if it isn't, the first free one is used).

The real model names are never sent to the app, only id / name / description /
free.

If models.json is missing or broken, the built-in list below is used and the
problem is logged, so /chat never stops working because of a typo.
"""

import os
import json
import logging

log = logging.getLogger("wren-backend")

MODELS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.json")

_BUILTIN = {
    "default": "sonora_lite",
    "models": [
        {"id": "sonora_lite", "name": "Sonora 1.0 lite", "description": "Fast and light",
         "free": True, "model": "default"},
        {"id": "sonora_flash", "name": "Sonora 1.0 flash", "description": "Fast and balanced",
         "free": False, "model": "default"},
        {"id": "sonora_pro", "name": "Sonora 1.1 pro", "description": "Most capable",
         "free": False, "model": "default"},
    ],
}

_cache = {"mtime": None, "cfg": None}


def _clean(raw) -> dict:
    """Validate a parsed models.json. Raises ValueError if unusable."""
    if not isinstance(raw, dict):
        raise ValueError("top level must be an object")
    out, seen = [], set()
    for it in raw.get("models") or []:
        if not isinstance(it, dict):
            continue
        mid = str(it.get("id") or "").strip()
        name = str(it.get("name") or "").strip()
        if not mid or not name or mid in seen:
            continue
        seen.add(mid)
        out.append({
            "id": mid,
            "name": name,
            "description": str(it.get("description") or "").strip(),
            "free": bool(it.get("free")),
            "model": str(it.get("model") or "").strip(),
        })
    if not out:
        raise ValueError("no usable models in the list")
    default = str(raw.get("default") or "").strip()
    free_ids = [m["id"] for m in out if m["free"]]
    if default not in seen or default not in free_ids:
        default = free_ids[0] if free_ids else out[0]["id"]
    for m in out:
        if m["id"] == default:
            m["free"] = True            # free users must always have a model
    return {"default": default, "models": out}


def get_config() -> dict:
    """The current list (re-read only when models.json changes)."""
    try:
        mtime = os.path.getmtime(MODELS_FILE)
    except OSError:
        mtime = None
    if _cache["cfg"] is not None and _cache["mtime"] == mtime:
        return _cache["cfg"]
    cfg = None
    if mtime is not None:
        try:
            with open(MODELS_FILE, "r", encoding="utf-8") as f:
                cfg = _clean(json.load(f))
        except Exception as e:
            log.error(f"[models] models.json could not be used ({type(e).__name__}: {e}); "
                      f"using the built-in list")
    else:
        log.warning("[models] models.json not found next to main.py; using the built-in list")
    if cfg is None:
        cfg = _clean(_BUILTIN)
    _cache["mtime"], _cache["cfg"] = mtime, cfg
    return cfg


def public_list() -> dict:
    """What GET /models returns: no real model names."""
    cfg = get_config()
    return {
        "default": cfg["default"],
        "models": [{"id": m["id"], "name": m["name"],
                    "description": m["description"], "free": m["free"]}
                   for m in cfg["models"]],
    }


def resolve(requested, is_premium: bool, default_model: str):
    """-> (id_used, provider_model) for a /chat request.

    `requested` is whatever the app sent as "model". An id that is unknown (an
    old app version, or one of the app's own helper calls) runs on the default.
    A model that is not free, asked for by a free user, runs on the default
    too. `default_model` is the OPENAI_MODEL from Render."""
    cfg = get_config()
    by_id = {m["id"]: m for m in cfg["models"]}
    entry = by_id.get(str(requested or "").strip())
    if entry is None or (not entry["free"] and not is_premium):
        entry = by_id[cfg["default"]]
    real = entry["model"]
    if not real or real.lower() == "default":
        real = default_model
    return entry["id"], real
