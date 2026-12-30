#!/usr/bin/env python3
"""
Two-pass indexed-weights agent for the Jetson TX1 (VLM + overlay capable).

  Route  -> master pass on base weights picks an index id (+ use_vision)
  Swap   -> llama-server switches to that index's LoRA (or base weights)
  Execute-> answer with the index system prompt, recent corrections, and
            live camera JPEG (when VLM mode is active) or detector summary.
            Extracts any OVERLAY: [...] JSON block for live video drawing.

Grok (xAI) and Claude (Anthropic) are called ONLY when the user explicitly asks:
message starts with "/grok" or "/claude", or the caller passes ask_grok=True
or ask_claude=True (the "Ask Grok" / "Ask Claude" buttons).

Python 3.6 compatible. Stdlib only.
"""
import os
import re
import sys
import glob
import json
import tempfile
import base64
import time
import threading
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api_use
import chat_turns
import weight_index
import training_sets
import lora_trainer

LLAMA_URL = weight_index.LLAMA_URL
VLM_MODE = os.environ.get("AGENT_VLM_MODE", "0") == "1"
XAI_KEY_PATH = os.path.expanduser("~/.config/agent/xai_key")
XAI_URL = "https://api.x.ai/v1/chat/completions"
# Defaults verified against docs.x.ai and platform.claude.com on Dec 24, 2026.
# The previous defaults (grok-3, grok-2-vision-1212, claude-sonnet-4-20250514) are retired.
XAI_MODEL = os.environ.get("XAI_MODEL", "grok-4.7")
XAI_VISION_MODEL = os.environ.get("XAI_VISION_MODEL", "")  # optional legacy override for image calls
# Retired xAI slugs: grok-2-vision-1212 now returns HTTP 404. Ignore them if still set in the environment.
RETIRED_GROK_MODELS = ("grok-2-vision-1212", "grok-2-1212", "grok-vision-beta", "grok-beta", "grok-3")
if XAI_MODEL in RETIRED_GROK_MODELS:
    XAI_MODEL = "grok-4.7"
if XAI_VISION_MODEL in RETIRED_GROK_MODELS:
    XAI_VISION_MODEL = ""
ANTHROPIC_KEY_PATH = os.path.expanduser("~/.config/agent/anthropic_key")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = os.environ.get("ANTHROPIC_MODEL") or os.environ.get("CLAUDE_MODEL") or "claude-sonnet-5-6"

# Curated choices for the UI model selectors. Every listed model accepts image input,
# so the same choice is used for text-only and camera-JPEG requests.
GROK_MODELS = [
    {"id": "grok-4.7", "label": "Grok 4.7 (flagship)"},
    {"id": "grok-4.6", "label": "Grok 4.6"},
    {"id": "grok-4.5", "label": "Grok 4.5"},
    {"id": "grok-4.3", "label": "Grok 4.3 (lower cost)"},
    {"id": "grok-4.20-0309-reasoning", "label": "Grok 4.20 reasoning"},
    {"id": "grok-4.20-0309-non-reasoning", "label": "Grok 4.20 non-reasoning"},
]
CLAUDE_MODELS = [
    {"id": "claude-sonnet-5-6", "label": "Claude Sonnet 5.6 (balanced)"},
    {"id": "claude-opus-5-6", "label": "Claude Opus 5.6"},
    {"id": "claude-haiku-5-5", "label": "Claude Haiku 5.5 (fastest)"},
    {"id": "claude-fable-5-2", "label": "Claude Fable 5.2"},
    {"id": "claude-sonnet-5-5", "label": "Claude Sonnet 5.5"},
    {"id": "claude-sonnet-5", "label": "Claude Sonnet 5"},
    {"id": "claude-opus-5-5", "label": "Claude Opus 5.5"},
    {"id": "claude-opus-5", "label": "Claude Opus 5"},
    {"id": "claude-sonnet-4-6", "label": "Claude Sonnet 4.6"},
    {"id": "claude-haiku-4-5-20251001", "label": "Claude Haiku 4.5"},
]
MODEL_PREFS_LOCK = threading.RLock()
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")

# ---------------------------------------------------------------- config dir / providers
# All API keys and model prefs live in ~/.config/agent (override with AGENT_CONFIG_DIR).
PROVIDER_ORDER = ["grok", "claude", "openai", "gemini", "openrouter", "base44"]

OPENAI_MODELS = [
    {"id": "gpt-5.2", "label": "GPT-5.2"},
    {"id": "gpt-5", "label": "GPT-5"},
    {"id": "gpt-5-mini", "label": "GPT-5 mini"},
    {"id": "gpt-4.1", "label": "GPT-4.1"},
    {"id": "gpt-4o", "label": "GPT-4o"},
    {"id": "gpt-4o-mini", "label": "GPT-4o mini"},
]
GEMINI_MODELS = [
    {"id": "gemini-2.5-pro", "label": "Gemini 2.5 Pro"},
    {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash"},
    {"id": "gemini-2.0-flash", "label": "Gemini 2.0 Flash"},
]
OPENROUTER_MODELS = [
    {"id": "openai/gpt-5.2", "label": "OpenAI GPT-5.2"},
    {"id": "anthropic/claude-sonnet-4.5", "label": "Anthropic Claude Sonnet 4.5"},
    {"id": "google/gemini-2.5-pro", "label": "Google Gemini 2.5 Pro"},
    {"id": "google/gemini-2.5-flash", "label": "Google Gemini 2.5 Flash"},
    {"id": "x-ai/grok-4", "label": "xAI Grok 4"},
    {"id": "meta-llama/llama-3.3-70b-instruct", "label": "Meta Llama 3.3 70B"},
]
# Base44 InvokeLLM preset ids (docs.base44.com "Supported Models"); "automatic" lets Base44 pick.
BASE44_MODELS = [
    {"id": "automatic", "label": "Automatic (Base44 picks)"},
    {"id": "claude_sonnet_5_6", "label": "Claude Sonnet 5.6"},
    {"id": "claude_opus_5_6", "label": "Claude Opus 5.6"},
    {"id": "claude-sonnet-5", "label": "Claude Sonnet 5"},
    {"id": "gpt_6_2_sol", "label": "GPT-6.2 Sol"},
    {"id": "gpt_6_luna", "label": "GPT-6 Luna"},
    {"id": "gemini_3_8_flash", "label": "Gemini 3.8 Flash"},
    {"id": "gemini_3_1_pro", "label": "Gemini 3.1 Pro"},
    {"id": "glm_5_2", "label": "GLM 5.2"},
]
BASE44_DEFAULT_SERVER = "https://base44.app"

PROVIDERS = {
    "grok": {
        "label": "Grok", "group": "xAI Grok", "api": "openai",
        "url": XAI_URL, "key_file": "xai_key", "env": ["XAI_API_KEY"],
        "models": GROK_MODELS, "default_model": "grok-4.7",
    },
    "claude": {
        "label": "Claude", "group": "Anthropic Claude", "api": "anthropic",
        "url": ANTHROPIC_URL, "key_file": "anthropic_key", "env": ["ANTHROPIC_API_KEY"],
        "models": CLAUDE_MODELS, "default_model": "claude-sonnet-5-6",
    },
    "openai": {
        "label": "OpenAI", "group": "OpenAI", "api": "openai",
        "url": "https://api.openai.com/v1/chat/completions", "key_file": "openai_key",
        "env": ["OPENAI_API_KEY"], "models": OPENAI_MODELS, "default_model": "gpt-5.2",
    },
    "gemini": {
        "label": "Gemini", "group": "Google Gemini", "api": "openai",
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "key_file": "gemini_key", "env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "models": GEMINI_MODELS, "default_model": "gemini-2.5-flash",
    },
    "openrouter": {
        "label": "OpenRouter", "group": "OpenRouter", "api": "openai",
        "url": "https://openrouter.ai/api/v1/chat/completions", "key_file": "openrouter_key",
        "env": ["OPENROUTER_API_KEY"], "models": OPENROUTER_MODELS, "default_model": "openai/gpt-5.2",
    },
    "base44": {
        "label": "Base44", "group": "Base44", "api": "base44",
        "url": "", "key_file": "base44_key", "env": ["BASE44_API_KEY"],
        "models": BASE44_MODELS, "default_model": "automatic",
    },
}


def config_dir():
    env = (os.environ.get("AGENT_CONFIG_DIR") or "").strip()
    if env:
        return os.path.expanduser(env)
    return os.path.expanduser("~/.config/agent")


def _ensure_config_dir():
    d = config_dir()
    if not os.path.isdir(d):
        os.makedirs(d)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d


def provider_key_path(provider):
    return os.path.join(config_dir(), PROVIDERS[provider]["key_file"])


def base44_config_path():
    return os.path.join(config_dir(), "base44_config.json")


def normalize_provider(provider):
    p = str(provider or "").strip().lower()
    aliases = {"xai": "grok", "anthropic": "claude", "google": "gemini", "base_44": "base44"}
    p = aliases.get(p, p)
    return p if p in PROVIDERS else None


def _read_key_file(provider):
    path = provider_key_path(provider)
    try:
        if os.path.exists(path):
            with open(path) as f:
                return f.read().strip()
    except (IOError, OSError):
        pass
    return ""


def _env_key(provider):
    for name in PROVIDERS[provider]["env"]:
        val = (os.environ.get(name) or "").strip()
        if val:
            return val
    return ""


def get_provider_key(provider):
    """Key saved from the API keys menu (file) wins over the environment variable."""
    provider = normalize_provider(provider)
    if not provider:
        return ""
    return _read_key_file(provider) or _env_key(provider)


def _missing_key_error(provider):
    info = PROVIDERS[provider]
    return ("No %s API key found. Open the API keys menu in the browser and paste it, or save it with: "
            "mkdir -p ~/.config/agent && echo '...' > ~/.config/agent/%s && chmod 600 ~/.config/agent/%s"
            % (info["label"], info["key_file"], info["key_file"]))


def mask_key(key):
    key = (key or "").strip()
    if not key:
        return ""
    if len(key) <= 8:
        return "..." + key[-2:]
    return key[:4] + "..." + key[-4:]


def load_base44_config():
    cfg = {}
    try:
        with open(base44_config_path()) as f:
            data = json.load(f)
        if isinstance(data, dict):
            cfg = data
    except (IOError, OSError, ValueError):
        cfg = {}
    app_id = str(cfg.get("app_id") or "").strip() or (os.environ.get("BASE44_APP_ID") or "").strip()
    endpoint = str(cfg.get("endpoint_url") or "").strip() or (os.environ.get("BASE44_API_URL") or "").strip()
    return {"app_id": app_id, "endpoint_url": endpoint}


def base44_endpoint():
    """Resolve the Base44 InvokeLLM URL, or raise a helpful error."""
    cfg = load_base44_config()
    endpoint = cfg["endpoint_url"]
    app_id = cfg["app_id"]
    if endpoint:
        if "{app_id}" in endpoint:
            if not app_id:
                raise RuntimeError("Base44 endpoint URL uses {app_id} but no Base44 App ID is set. "
                                   "Add the App ID in the API keys menu.")
            endpoint = endpoint.replace("{app_id}", app_id)
        if not re.match(r"^https?://", endpoint):
            raise RuntimeError("Base44 endpoint URL must start with http:// or https://")
        return endpoint
    if not app_id:
        raise RuntimeError("Base44 needs your App ID (or a full endpoint URL). Add it in the API keys menu, "
                           "or set BASE44_APP_ID. The App ID is in your Base44 app's URL / settings.")
    if not re.match(r"^[A-Za-z0-9_-]{1,128}$", app_id):
        raise RuntimeError("Base44 App ID looks invalid.")
    return "%s/api/apps/%s/integration-endpoints/Core/InvokeLLM" % (BASE44_DEFAULT_SERVER, app_id)


def provider_ready(provider):
    provider = normalize_provider(provider)
    if not provider or not get_provider_key(provider):
        return False
    if provider == "base44":
        try:
            base44_endpoint()
        except RuntimeError:
            return False
    return True


def keys_status():
    """Masked key status for every provider. Never includes a raw key."""
    out = {}
    for p in PROVIDER_ORDER:
        file_key = _read_key_file(p)
        env_key = _env_key(p)
        key = file_key or env_key
        source = "file" if file_key else ("env" if env_key else "none")
        extra = {}
        if p == "base44":
            extra = load_base44_config()
        out[p] = {
            "label": PROVIDERS[p]["label"],
            "configured": bool(key),
            "source": source,
            "masked": mask_key(key),
            "ready": provider_ready(p),
            "extra": extra,
        }
    return {"ok": True, "providers": out}


def _atomic_write_secret(path, text):
    directory = _ensure_config_dir()
    fd, tmp = tempfile.mkstemp(prefix=".key.", suffix=".tmp", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _save_base44_extra(app_id=None, endpoint_url=None):
    if app_id is None and endpoint_url is None:
        return None
    cfg = {}
    try:
        with open(base44_config_path()) as f:
            data = json.load(f)
        if isinstance(data, dict):
            cfg = data
    except (IOError, OSError, ValueError):
        cfg = {}
    if app_id is not None:
        app_id = str(app_id).strip()
        if app_id and not re.match(r"^[A-Za-z0-9_-]{1,128}$", app_id):
            return "invalid Base44 App ID"
        cfg["app_id"] = app_id
    if endpoint_url is not None:
        endpoint_url = str(endpoint_url).strip()
        if endpoint_url and not re.match(r"^https?://\S+$", endpoint_url):
            return "Base44 endpoint URL must start with http:// or https://"
        cfg["endpoint_url"] = endpoint_url
    _ensure_config_dir()
    _atomic_write_json(base44_config_path(), cfg)
    return None


def _apply_key_update(provider, spec):
    provider = normalize_provider(provider)
    if not provider:
        return "unknown provider"
    if isinstance(spec, str):
        spec = {"key": spec}
    if not isinstance(spec, dict):
        return "invalid key entry for %s" % provider
    if spec.get("clear"):
        path = provider_key_path(provider)
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError as e:
            return "could not clear %s key: %s" % (provider, e)
    else:
        key = spec.get("key")
        if key is not None and not isinstance(key, str):
            key = str(key)
        if isinstance(key, str) and key.strip():
            key = key.strip()
            if len(key) > 4096 or re.search(r"\s", key):
                return "invalid %s key (contains spaces or is too long)" % provider
            _atomic_write_secret(provider_key_path(provider), key + "\n")
    if provider == "base44":
        err = _save_base44_extra(spec.get("app_id"), spec.get("endpoint_url"))
        if err:
            return err
    return None


def save_keys(data):
    """POST /api/keys body: {provider, key, clear, app_id, endpoint_url} or {keys: {provider: {...}|str}}.
    Returns keys_status() with ok flag. Never echoes raw keys."""
    if not isinstance(data, dict):
        return {"ok": False, "error": "invalid body"}
    updates = []
    if isinstance(data.get("keys"), dict):
        for p, spec in data["keys"].items():
            updates.append((p, spec))
    if data.get("provider"):
        updates.append((data.get("provider"), data))
    if not updates:
        return {"ok": False, "error": "provider or keys required"}
    for p, spec in updates:
        if not normalize_provider(p):
            out = keys_status()
            out.update({"ok": False, "error": "unknown provider: %s" % str(p)[:40]})
            return out
        if isinstance(spec, dict) and spec.get("key") not in (None, "") and not isinstance(spec.get("key"), str):
            pass
    try:
        for p, spec in updates:
            err = _apply_key_update(p, spec)
            if err:
                out = keys_status()
                out.update({"ok": False, "error": err})
                return out
    except (IOError, OSError) as e:
        out = keys_status()
        out.update({"ok": False, "error": "could not save key: %s" % e})
        return out
    out = keys_status()
    out["saved"] = True
    return out


MODEL_PREFS_LOCK = threading.RLock()
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")

# ---------------------------------------------------------------- model selection
# David's API model picks are saved to ~/.config/agent/model_prefs.json.
# Selecting a model never calls any external API; it only changes which model an
# explicit /grok, /claude, /openai, /api ... command, the Ask button, or a fix button uses.

def model_prefs_path():
    return os.path.join(config_dir(), "model_prefs.json")


def valid_model_id(value):
    if not isinstance(value, str):
        return False
    return bool(_MODEL_ID_RE.match(value.strip()))


def _read_prefs_raw():
    try:
        with open(model_prefs_path()) as f:
            data = json.load(f)
    except (IOError, OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_model_prefs():
    data = _read_prefs_raw()
    out = {}
    for p in PROVIDER_ORDER:
        val = data.get(p + "_model")
        if isinstance(val, str) and valid_model_id(val):
            out[p + "_model"] = val.strip()
    ap = normalize_provider(data.get("active_provider")) if isinstance(data.get("active_provider"), str) else None
    if ap:
        out["active_provider"] = ap
    am = data.get("active_model")
    if isinstance(am, str) and valid_model_id(am):
        out["active_model"] = am.strip()
    return out


def _default_grok_model(with_image=False):
    if with_image and XAI_VISION_MODEL and not os.environ.get("XAI_MODEL"):
        return XAI_VISION_MODEL
    return XAI_MODEL


def _default_provider_model(provider, with_image=False):
    if provider == "grok":
        return _default_grok_model(with_image)
    if provider == "claude":
        return os.environ.get("ANTHROPIC_MODEL") or os.environ.get("CLAUDE_MODEL") or CLAUDE_MODEL
    env_names = {"openai": "OPENAI_MODEL", "gemini": "GEMINI_MODEL", "openrouter": "OPENROUTER_MODEL",
                 "base44": "BASE44_MODEL"}
    env_val = (os.environ.get(env_names.get(provider, "")) or "").strip()
    if env_val and valid_model_id(env_val):
        return env_val
    return PROVIDERS[provider]["default_model"]


def get_provider_model(provider, with_image=False):
    provider = normalize_provider(provider) or "grok"
    with MODEL_PREFS_LOCK:
        prefs = _load_model_prefs()
    return prefs.get(provider + "_model") or _default_provider_model(provider, with_image)


def get_selected_models():
    """Return (grok_model, claude_model): saved pick, else env var, else default."""
    return get_provider_model("grok"), get_provider_model("claude")


def get_active_selection():
    """Return (active_provider, active_model) for the unified API model selector."""
    with MODEL_PREFS_LOCK:
        prefs = _load_model_prefs()
    provider = prefs.get("active_provider") or "grok"
    model = prefs.get(provider + "_model") or prefs.get("active_model") or _default_provider_model(provider)
    return provider, model


def _model_choices(curated, current):
    out = [dict(m) for m in curated]
    ids = [m["id"] for m in out]
    if current and current not in ids:
        out.append({"id": current, "label": current + " (custom)"})
    return out


def model_selection_status():
    grok, claude = get_selected_models()
    active_provider, active_model = get_active_selection()
    providers = []
    for p in PROVIDER_ORDER:
        cur = get_provider_model(p)
        providers.append({
            "id": p,
            "label": PROVIDERS[p]["label"],
            "group": PROVIDERS[p]["group"],
            "model": cur,
            "models": _model_choices(PROVIDERS[p]["models"], cur),
            "configured": bool(get_provider_key(p)),
            "ready": provider_ready(p),
        })
    return {
        "grok_model": grok,
        "claude_model": claude,
        "grok_models": _model_choices(GROK_MODELS, grok),
        "claude_models": _model_choices(CLAUDE_MODELS, claude),
        "active_provider": active_provider,
        "active_model": active_model,
        "active_label": PROVIDERS[active_provider]["label"],
        "providers": providers,
        "model_prefs_path": model_prefs_path(),
    }


def _atomic_write_json(path, obj):
    directory = os.path.dirname(path) or "."
    if not os.path.isdir(directory):
        os.makedirs(directory)
    fd, tmp = tempfile.mkstemp(prefix=".model_prefs.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _env_flag(name):
    v = os.environ.get(name)
    if v is None or not str(v).strip():
        return None
    return str(v).strip().lower() not in ("0", "false", "off", "no")


def get_idle_auto_learn():
    """Idle camera auto-learn toggle. AGENT_IDLE_LEARN=0|1 overrides the saved pref."""
    env = _env_flag("AGENT_IDLE_LEARN")
    if env is not None:
        return env
    raw = _read_prefs_raw()
    if "idle_auto_learn" in raw:
        return bool(raw.get("idle_auto_learn"))
    return True


def set_idle_auto_learn(enabled):
    """Persist idle_auto_learn in model_prefs.json, keeping other prefs."""
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in ("0", "false", "off", "no", "")
    with MODEL_PREFS_LOCK:
        raw = _read_prefs_raw()
        raw["idle_auto_learn"] = bool(enabled)
        try:
            _atomic_write_json(model_prefs_path(), raw)
        except (IOError, OSError) as e:
            return {"ok": False, "error": "could not save idle_auto_learn: %s" % e}
    return {"ok": True, "idle_auto_learn": get_idle_auto_learn(), "saved": bool(enabled) == bool(raw["idle_auto_learn"])}


def save_model_selection(grok_model=None, claude_model=None, active_provider=None, active_model=None,
                         provider=None, model=None, **provider_models):
    """Persist picks. Accepts legacy grok_model / claude_model, the unified
    active_provider + active_model, provider + model, or <provider>_model kwargs.
    Returns the updated model_selection_status() with ok=True, or {"ok": False, "error": ...}."""
    updates = {}
    legacy = {"grok_model": grok_model, "claude_model": claude_model}
    for k, v in provider_models.items():
        if k.endswith("_model") and k[:-6] in PROVIDERS:
            legacy[k] = v
    for k, v in legacy.items():
        if v is None:
            continue
        if not valid_model_id(v):
            return {"ok": False, "error": "invalid %s" % k}
        updates[k] = v.strip()
    if provider is not None or (active_provider is None and model is not None and active_model is None):
        active_provider = provider if provider is not None else active_provider
        if active_model is None:
            active_model = model
    if active_provider is not None:
        ap = normalize_provider(active_provider)
        if not ap:
            return {"ok": False, "error": "unknown provider: %s" % str(active_provider)[:40]}
        updates["active_provider"] = ap
        if active_model not in (None, ""):
            if not valid_model_id(active_model):
                return {"ok": False, "error": "invalid active_model"}
            updates["active_model"] = active_model.strip()
            updates[ap + "_model"] = active_model.strip()
    elif active_model is not None:
        return {"ok": False, "error": "active_provider required with active_model"}
    if not updates:
        return {"ok": False, "error": "grok_model, claude_model, or active_provider required"}
    with MODEL_PREFS_LOCK:
        raw = _read_prefs_raw()
        raw.update(updates)
        # Keep active_model in sync with the active provider's saved pick.
        ap = normalize_provider(raw.get("active_provider")) or "grok"
        if ap + "_model" in raw and valid_model_id(raw.get(ap + "_model")):
            raw["active_model"] = raw[ap + "_model"]
        elif "active_provider" in updates:
            raw["active_model"] = _default_provider_model(ap)
        try:
            _atomic_write_json(model_prefs_path(), raw)
        except (IOError, OSError) as e:
            return {"ok": False, "error": "could not save model selection: %s" % e}
    out = model_selection_status()
    out["ok"] = True
    out["saved"] = True
    return out


def resolve_call_model(provider, grok_model=None, claude_model=None, model=None, with_image=False):
    """Model for one explicit call: per-request override, else saved pick, else env/default.

    Raises ValueError for an invalid override id.
    """
    provider = normalize_provider(provider) or (provider or "").strip().lower()
    specific = grok_model if provider == "grok" else (claude_model if provider == "claude" else None)
    override = specific if specific not in (None, "") else model
    if override not in (None, ""):
        if not valid_model_id(override):
            raise ValueError("invalid %s model id: %s" % (provider, str(override)[:80]))
        return override.strip()
    with MODEL_PREFS_LOCK:
        prefs = _load_model_prefs()
    if provider == "grok":
        if prefs.get("grok_model"):
            return prefs["grok_model"]
        if with_image and XAI_VISION_MODEL and not os.environ.get("XAI_MODEL"):
            return XAI_VISION_MODEL
        return XAI_MODEL
    if provider not in PROVIDERS:
        return prefs.get("claude_model") or CLAUDE_MODEL
    return prefs.get(provider + "_model") or _default_provider_model(provider)


# llama-server handles one slot on the TX1; serialize route/swap/execute.
LLM_LOCK = threading.RLock()

VISION_WORDS = [
    "see", "seeing", "look", "looking", "camera", "video", "frame", "view",
    "detect", "detected", "object", "objects", "visible", "scene", "watch",
    "in front", "around you", "what is there", "what's there", "who is",
    "what is that", "what's that", "whats that", "what is this", "what's this", "whats this",
    "zoom", "zoom in", "look closer", "closer look", "close up",
    "path", "ahead", "clear", "obstacle", "obstacles", "blocking", "blocked",
    "in the way", "way clear", "free space", "corridor",
    "how far", "distance", "far away", "how close", "nearby", "nearest", "closest",
    "moved", "moving", "motion", "did anything move", "anything move", "something move",
    "what moved", "changed",
    "on the left", "on the right", "to the left", "to the right",
    "in the center", "in the middle", "on the floor", "on the ground",
    "picture", "image", "show me", "holding", "desk", "table", "room",
    "read", "text", "sign", "color", "wearing",
]
# Questions about what is in front of him that name nothing from VISION_WORDS.
_SCENE_RE = re.compile(
    r"^(?:(?:hey|ok|okay|so|and|now|please|can you|could you) )*(?:"
    r"describe (?:the|this|that|these|those|your surroundings|what|everything)\b"
    r"|(?:is|are) there (?:a|an|any|anyone|anybody|anything|some|someone|somebody|something|people|more)\b"
    r"|(?:is|are) (?:the|that|this|those|these) .*\b(?:open|closed|on|off|empty|full|lit|there|here|dirty|clean)$"
    r"|(?:is|are) (?:anyone|anybody|someone|somebody|anything|something) (?:there|here|around|outside|home|in|at|on|near)\b"
    r"|what colou?r\b|what do you notice\b|what(?: is|s|'s) (?:behind|under|beneath|below|above|beside|between|next to|near|on top of|inside|on|in) (?:the|that|this|my)\b"
    r"|what(?: is|s|'s) happening\b|how many .*\b(?:on|in|under|near|behind|beside) the\b|how many (?:people|chairs|things) (?:are|do)\b"
    r"|read (?:the|this|that|me)\b|tell me about (?:the|this|that) (?:picture|image|scene|view)\b)")


def is_scene_question(text):
    return bool(_SCENE_RE.match(re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower()).strip()))


OVERLAY_WORDS = [
    "highlight", "point", "point out", "point to", "circle", "arrow",
    "draw", "overlay", "mark", "label", "where is", "where's", "locate",
    "find the", "show where", "show me where", "where are", "box around", "put a box",
    "outline", "bounding box", "boxes around", "draw boxes", "detect objects",
    "detect everything", "video overlay",
    "clear overlay", "clear the overlay", "erase overlay", "remove overlay",
]
# Explicit robot motion / actuator commands (checked before general scene words so
# "drive forward if the path is clear" routes to robot_control WITH use_vision=True,
# while scene-motion questions like "did anything move?" route to vision_scene).
ROBOT_ACTION_WORDS = [
    "drive", "turn", "stop", "forward", "backward", "reverse",
    "motor", "motors", "wheel", "wheels", "rotate", "navigate", "go to",
    "arm", "grip", "gripper", "steer", "speed up", "slow down",
    "move forward", "move backward", "move back", "move left", "move right",
    "back up",
]
ROBOT_WORDS = ROBOT_ACTION_WORDS + ["move"]

OVERLAY_INSTRUCTIONS = (
    "To draw on the live video, call simple drawing functions at the end of your reply in 0..1000 coordinates "
    "(0,0 top-left; 1000,1000 bottom-right):\n"
    'draw_circle(x, y, r, "label", "color")\n'
    'draw_box(x, y, w, h, "label", "color")\n'
    'draw_line(x1, y1, x2, y2, "label", "color")\n'
    'draw_label(x, y, "text", "color")\n'
    "clear_overlay()\n"
    "none()  (call none() if the requested object is not visible)"
)

# Strict GBNF grammar for llama-server /v1/chat/completions when drawing is requested.
# The reply MUST begin directly with a drawing call (or none() when the object is
# absent, so SmolVLM-500M is never forced to hallucinate a bounding box), coordinates
# are limited to 0..1000, labels/colors are short quoted strings, and a reply holds
# 1 to 4 calls.
_GBNF_DEF = "::" + "="
DRAWING_GBNF = (
    'root' + _GBNF_DEF +" " + 'ws? calls ws?\n'
    'calls' + _GBNF_DEF + ' none-call | call (sep call){0,3}\n'
    'sep' + _GBNF_DEF +" " + '[ \\t\\n;]+\n'
    'call' + _GBNF_DEF +" " + 'draw-box | draw-circle | draw-line | draw-arrow | draw-label | clear-overlay\n'
    'none-call' + _GBNF_DEF +" " + '"none(" ws? ")" | "not_found(" ws? ")"\n'
    'draw-box' + _GBNF_DEF +" " + '"draw_box(" args4 opt-label ")"\n'
    'draw-circle' + _GBNF_DEF +" " + '"draw_circle(" num ws "," ws num ws "," ws num opt-label ")"\n'
    'draw-line' + _GBNF_DEF +" " + '"draw_line(" args4 opt-label ")"\n'
    'draw-arrow' + _GBNF_DEF +" " + '"draw_arrow(" args4 opt-label ")"\n'
    'draw-label' + _GBNF_DEF +" " + '"draw_label(" num ws "," ws num ws "," ws str (ws "," ws str)? ws? ")"\n'
    'clear-overlay' + _GBNF_DEF +" " + '"clear_overlay(" ws? ")"\n'
    'args4' + _GBNF_DEF +" " + 'num ws "," ws num ws "," ws num ws "," ws num\n'
    'opt-label' + _GBNF_DEF +" " + '(ws "," ws str (ws "," ws str)?)? ws?\n'
    'num' + _GBNF_DEF +" " + '"1000" | [1-9] [0-9] [0-9] | [1-9] [0-9] | [0-9]\n'
    'str' + _GBNF_DEF + ' "\\"" [^"\\\\\\n]{1,16} "\\""\n'
    'ws' + _GBNF_DEF +" " + '" "?\n'
)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{3,8}$")
_NAMED_COLORS = {
    "red": "#ef4444",
    "green": "#22c55e",
    "lime": "#84cc16",
    "blue": "#38bdf8",
    "cyan": "#22d3ee",
    "yellow": "#facc15",
    "orange": "#f97316",
    "purple": "#a855f7",
    "pink": "#ec4899",
    "magenta": "#e879f9",
    "white": "#f8fafc",
    "black": "#0f172a",
}
_DRAW_CALL_RE = re.compile(
    r"\b(draw_box|draw_circle|draw_line|draw_arrow|draw_label|clear_overlay|none|not_found)\s*\(([^\)\n]*)\)",
    re.I,
)
_XML_OVERLAY_RE = re.compile(r"<overlay>(.*?)</overlay>", re.I | re.S)


def _clamp(val, lo=0.0, hi=1000.0):
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if v < lo:
        v = lo
    if v > hi:
        v = hi
    return round(v, 1)


def _clean_color(val, default="#38bdf8"):
    if isinstance(val, str):
        s = val.strip()
        if _HEX_COLOR_RE.match(s):
            return s
        named = _NAMED_COLORS.get(s.lower())
        if named:
            return named
    return default


def _clean_label(val):
    if val is None:
        return ""
    return str(val).strip()[:48]


def _maybe_scale_unit(vals):
    """If all numeric coordinates are in 0..1 (fractional), scale to 0..1000."""
    nums = []
    for v in vals:
        try:
            nums.append(float(v))
        except (TypeError, ValueError):
            return vals
    if nums and all(0.0 <= n <= 1.0 for n in nums) and any(0.0 < n < 1.0 for n in nums):
        return [n * 1000.0 for n in nums]
    return vals


def _normalize_overlay_item(item):
    if not isinstance(item, dict):
        return None
    kind = str(item.get("type") or item.get("shape") or "").strip().lower()
    if kind in ("rect", "rectangle", "bbox"):
        kind = "box"
    elif kind in ("text", "tag"):
        kind = "label"
    if kind not in ("box", "circle", "arrow", "line", "label"):
        return None

    color = _clean_color(item.get("color"))
    label = _clean_label(item.get("label") or item.get("text"))

    if kind == "box":
        raw = _maybe_scale_unit([item.get("x"), item.get("y"), item.get("w"), item.get("h")])
        x = _clamp(raw[0])
        y = _clamp(raw[1])
        w = _clamp(raw[2], 1.0, 1000.0)
        h = _clamp(raw[3], 1.0, 1000.0)
        if None in (x, y, w, h):
            return None
        box_item = {"type": "box", "x": x, "y": y, "w": w, "h": h, "label": label, "color": color}
        if item.get("dashed"):
            box_item["dashed"] = True
        return box_item

    if kind == "circle":
        rx = item.get("x") if item.get("x") is not None else item.get("cx")
        ry = item.get("y") if item.get("y") is not None else item.get("cy")
        rr = item.get("r") if item.get("r") is not None else item.get("radius")
        raw = _maybe_scale_unit([rx, ry, rr])
        x = _clamp(raw[0])
        y = _clamp(raw[1])
        r = _clamp(raw[2], 2.0, 500.0)
        if None in (x, y, r):
            return None
        return {"type": "circle", "x": x, "y": y, "r": r, "label": label, "color": color}

    if kind in ("arrow", "line"):
        raw = _maybe_scale_unit([item.get("x1"), item.get("y1"), item.get("x2"), item.get("y2")])
        x1 = _clamp(raw[0])
        y1 = _clamp(raw[1])
        x2 = _clamp(raw[2])
        y2 = _clamp(raw[3])
        if None in (x1, y1, x2, y2):
            return None
        return {"type": kind, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "label": label, "color": color}

    if kind == "label":
        raw = _maybe_scale_unit([item.get("x"), item.get("y")])
        x = _clamp(raw[0])
        y = _clamp(raw[1])
        if None in (x, y) or not label:
            return None
        return {"type": "label", "x": x, "y": y, "label": label, "color": color}

    return None


def _try_decode_json(snippet):
    cleaned = re.sub(r",\s*([}\]])", r"\1", snippet)
    decoder = json.JSONDecoder()
    for ch in ("[", "{"):
        pos = cleaned.find(ch)
        if pos >= 0:
            try:
                obj, end = decoder.raw_decode(cleaned, pos)
                return obj, cleaned[end:]
            except ValueError:
                continue
    return None, snippet


def _split_call_args(arg_str):
    """Split a function call argument list respecting single/double quotes."""
    args = []
    cur = []
    quote = None
    esc = False
    for ch in arg_str:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == "\\" and quote:
            esc = True
            continue
        if quote:
            if ch == quote:
                quote = None
            else:
                cur.append(ch)
            continue
        if ch in ('"', "'"):
            quote = ch
            continue
        if ch == ",":
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail or args:
        args.append(tail)
    return [a for a in args if a != ""]


def _parse_call_args(arg_str):
    pos = []
    kw = {}
    for tok in _split_call_args(arg_str):
        m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(.*)$", tok)
        if m:
            val = m.group(2).strip().strip('"').strip("'")
            kw[m.group(1).lower()] = val
        else:
            pos.append(tok.strip().strip('"').strip("'"))
    return pos, kw


def _draw_call_to_overlay(fn, arg_str):
    fn = fn.lower()
    if fn == "clear_overlay":
        return {"_clear": True}
    if fn in ("none", "not_found"):
        return {"_none": True}
    pos, kw = _parse_call_args(arg_str)

    def get_arg(idx, *names):
        for n in names:
            if n in kw:
                return kw[n]
        if idx < len(pos):
            return pos[idx]
        return None

    if fn == "draw_box":
        item = {
            "type": "box",
            "x": get_arg(0, "x"),
            "y": get_arg(1, "y"),
            "w": get_arg(2, "w", "width"),
            "h": get_arg(3, "h", "height"),
            "label": get_arg(4, "label", "text") or "",
            "color": get_arg(5, "color") or "",
        }
        return _normalize_overlay_item(item)

    if fn == "draw_circle":
        item = {
            "type": "circle",
            "x": get_arg(0, "x", "cx"),
            "y": get_arg(1, "y", "cy"),
            "r": get_arg(2, "r", "radius"),
            "label": get_arg(3, "label", "text") or "",
            "color": get_arg(4, "color") or "",
        }
        return _normalize_overlay_item(item)

    if fn in ("draw_line", "draw_arrow"):
        item = {
            "type": "line" if fn == "draw_line" else "arrow",
            "x1": get_arg(0, "x1"),
            "y1": get_arg(1, "y1"),
            "x2": get_arg(2, "x2"),
            "y2": get_arg(3, "y2"),
            "label": get_arg(4, "label", "text") or "",
            "color": get_arg(5, "color") or "",
        }
        return _normalize_overlay_item(item)

    if fn == "draw_label":
        item = {
            "type": "label",
            "x": get_arg(0, "x"),
            "y": get_arg(1, "y"),
            "label": get_arg(2, "text", "label") or "",
            "color": get_arg(3, "color") or "",
        }
        return _normalize_overlay_item(item)

    return None


def _extract_raw_json_overlays(text):
    """Extract raw JSON object/array blocks that represent valid overlay items."""
    overlays = []
    decoder = json.JSONDecoder()
    # First check fenced json blocks, then raw top-level objects/arrays.
    out_parts = []
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch in ("{", "["):
            # Try decoding from idx
            snippet = re.sub(r",\s*([}\]])", r"\1", text[idx:])
            try:
                obj, rel_end = decoder.raw_decode(snippet, 0)
            except ValueError:
                out_parts.append(ch)
                idx += 1
                continue
            raw_items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
            found = []
            for it in raw_items:
                norm = _normalize_overlay_item(it)
                if norm is not None:
                    found.append(norm)
            if found:
                overlays.extend(found)
                # Advance past the decoded JSON in original text
                try:
                    _, orig_end = decoder.raw_decode(text, idx)
                except ValueError:
                    orig_end = idx + rel_end
                idx = orig_end
                continue
        out_parts.append(ch)
        idx += 1
    cleaned = "".join(out_parts)
    # Clean up empty markdown code fences left behind after stripping JSON
    cleaned = re.sub(r"```[a-zA-Z]*\s*```", "", cleaned)
    return cleaned, overlays


def parse_overlays_ex(text):
    """Extract overlays from draw_*() calls, <overlay> tags, OVERLAY: JSON, or raw JSON.

    Returns (clean_text, overlays, cleared).
    """
    if not text:
        return "", [], False

    work = text
    overlays = []
    cleared = False

    # 1. <overlay>...</overlay> XML blocks (can contain JSON or draw_* calls)
    def _sub_xml(m):
        inner = m.group(1) or ""
        found_any = False
        obj, _ = _try_decode_json(inner)
        if obj is not None:
            raw_items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
            for it in raw_items:
                norm = _normalize_overlay_item(it)
                if norm is not None:
                    overlays.append(norm)
                    found_any = True
        for cm in _DRAW_CALL_RE.finditer(inner):
            res = _draw_call_to_overlay(cm.group(1), cm.group(2))
            if res is not None:
                if res.get("_clear"):
                    cleared_holder[0] = True
                else:
                    overlays.append(res)
                found_any = True
        return "" if found_any else m.group(0)

    cleared_holder = [False]
    work = _XML_OVERLAY_RE.sub(_sub_xml, work)
    if cleared_holder[0]:
        cleared = True

    # 2. OVERLAY: [...] / OVERLAY: {...}
    m = re.search(r"(?:```[a-zA-Z]*\s*)?OVERLAY\s*:\s*", work, re.I)
    if m:
        start_idx = m.start()
        tail = work[m.end():]
        fence_m = re.match(r"```[a-zA-Z]*\s*", tail)
        tail_offset = fence_m.end() if fence_m else 0
        sub = tail[tail_offset:]
        obj, after_json = _try_decode_json(sub)
        if obj is not None:
            raw_items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
            for it in raw_items:
                norm = _normalize_overlay_item(it)
                if norm is not None:
                    overlays.append(norm)
            close_m = re.match(r"\s*```", after_json)
            consumed_after = close_m.end() if close_m else 0
            before = work[:start_idx].rstrip()
            after = after_json[consumed_after:].lstrip()
            work = (before + "\n" + after) if (before and after) else (before or after)

    # 3. Function-call drawing syntax: draw_box(...), draw_circle(...), draw_line(...), draw_arrow(...), draw_label(...), clear_overlay()
    none_holder = [False]

    def _sub_call(cm):
        res = _draw_call_to_overlay(cm.group(1), cm.group(2))
        if res is None:
            return cm.group(0)
        if res.get("_clear"):
            cleared_holder[0] = True
        elif res.get("_none"):
            none_holder[0] = True
        else:
            overlays.append(res)
        return ""

    work = _DRAW_CALL_RE.sub(_sub_call, work)
    if cleared_holder[0]:
        cleared = True

    # 4. Raw JSON object or array fallback (when model forgets OVERLAY: prefix)
    work, raw_ov = _extract_raw_json_overlays(work)
    if raw_ov:
        overlays.extend(raw_ov)

    # Tidy leftover punctuation/fences/blank lines
    work = re.sub(r"```[a-zA-Z]*\s*```", "", work)
    lines = [ln.rstrip() for ln in work.splitlines()]
    lines = [ln for ln in lines if ln.strip() not in ("", ";")]
    clean = "\n".join(lines).strip()
    if not clean:
        if overlays:
            clean = "Highlighted on the video."
        elif cleared:
            clean = "Cleared the video overlay."
        elif none_holder[0]:
            clean = "I don't see that in the current camera view."
    return clean, overlays, cleared


def parse_overlays(text):
    """Backwards-compatible wrapper returning (clean_text, overlays)."""
    clean, overlays, _ = parse_overlays_ex(text)
    return clean, overlays


def _api_name(url):
    """The API behind an address, for the list of what was sent."""
    host = url.split("/")[2] if "://" in url else url
    return next((p["label"] for p in PROVIDERS.values() if host in (p.get("url") or "")), "Base44")       # its address is set by the owner


def _post_json(url, payload, headers=None, timeout=120):
    """POST and return the parsed answer. To an API only if a person asked for it, see api_use.py."""
    row = api_use.sending(url, json.dumps(payload), _api_name(url), LLAMA_URL)
    try:
        got = _post(url, payload, headers, timeout)
    except BaseException:
        api_use.ended(row, False)
        raise
    api_use.ended(row, True)
    return got


def _post(url, payload, headers=None, timeout=120):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    turn = chat_turns.current()
    if turn is not None:
        turn.check()
        if url.startswith("http://"):       # llama-server: can be cut off half way
            status, body = turn.post(url, json.dumps(payload).encode("utf-8"), hdrs, timeout)
            body = body.decode("utf-8", "replace")
            if status >= 400:
                raise RuntimeError("HTTP %s from %s %s" % (status, url, body[:300]))
            return json.loads(body)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise RuntimeError("HTTP %s from %s %s" % (e.code, url, detail))


def repeat_penalty():
    """Repetition penalty for local replies (stops 'there is no X. there is no Y.' loops)."""
    try:
        val = float(os.environ.get("AGENT_REPEAT_PENALTY", "1.15"))
    except (TypeError, ValueError):
        val = 1.15
    return val if val > 0 else 1.15


def llama_chat(messages, lora=None, max_tokens=220, temperature=0.4, timeout=180, grammar=None):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "cache_prompt": True,
        "repeat_penalty": repeat_penalty(),
    }
    if lora is not None:
        payload["lora"] = lora
    if grammar:
        payload["grammar"] = grammar
    try:
        result = _post_json(LLAMA_URL + "/v1/chat/completions", payload, timeout=timeout)
    except RuntimeError:
        if not grammar:
            raise
        # Graceful fallback if llama-server rejects grammar on multimodal requests.
        payload.pop("grammar", None)
        result = _post_json(LLAMA_URL + "/v1/chat/completions", payload, timeout=timeout)
    try:
        return (result["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("unexpected llama-server reply: %s" % str(result)[:200])


def wants_grok(text, ask_grok=False):
    if ask_grok:
        return True
    return (text or "").strip().lower().startswith("/grok")


def strip_grok_prefix(text):
    t = (text or "").strip()
    if t.lower().startswith("/grok"):
        t = t[5:].lstrip(" :,-")
    return t


def wants_claude(text, ask_claude=False):
    if ask_claude:
        return True
    return (text or "").strip().lower().startswith("/claude")


def strip_claude_prefix(text):
    t = (text or "").strip()
    if t.lower().startswith("/claude"):
        t = t[7:].lstrip(" :,-")
    return t


def _has_word(text, words):
    low = " " + (text or "").lower() + " "
    for w in words:
        if " " in w:
            if w in low:
                return True
        elif re.search(r"\b" + re.escape(w) + r"\b", low):
            return True
    return False


def keyword_route(text):
    ids = [e.get("id") for e in weight_index.list_indices()]
    if is_scene_question(text) and "vision_scene" in ids:
        return {"index": "vision_scene", "use_vision": True, "method": "keywords"}
    if _has_word(text, OVERLAY_WORDS) and "vision_overlay" in ids:
        return {"index": "vision_overlay", "use_vision": True, "method": "keywords"}
    if _has_word(text, ROBOT_ACTION_WORDS) and "robot_control" in ids:
        return {"index": "robot_control", "use_vision": _has_word(text, VISION_WORDS), "method": "keywords"}
    if _has_word(text, VISION_WORDS) and "vision_scene" in ids:
        return {"index": "vision_scene", "use_vision": True, "method": "keywords"}
    if _has_word(text, ROBOT_WORDS) and "robot_control" in ids:
        return {"index": "robot_control", "use_vision": _has_word(text, VISION_WORDS), "method": "keywords"}
    fallback = "general" if "general" in ids else (ids[0] if ids else "general")
    return {"index": fallback, "use_vision": False, "method": "keywords"}


def catalog_lines():
    """[(index id, its line in the router prompt)]"""
    return [(e.get("id"), "- %s: %s" % (e.get("id"), e.get("description") or e.get("name")))
            for e in weight_index.list_indices() if e.get("id") not in weight_index.UNROUTED]


def _catalog_text():
    return "\n".join(line for _iid, line in catalog_lines())


def _parse_route_json(reply):
    if not reply:
        return None
    m = re.search(r"\{.*?\}", reply, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    idx = obj.get("index") or obj.get("index_id") or obj.get("id")
    if not isinstance(idx, str):
        return None
    entry = weight_index.get_index(idx.strip())
    if entry is None or entry.get("id") in weight_index.UNROUTED:
        return None
    uv = obj.get("use_vision", False)
    if isinstance(uv, str):
        uv = uv.strip().lower() in ("true", "yes", "1")
    return {"index": entry["id"], "use_vision": bool(uv)}


def route(text):
    """Pass 1: master router on base weights (or a registered 'router' LoRA)."""
    router_entry = weight_index.get_index("router")
    if router_entry and router_entry.get("path"):
        request, _ = weight_index.lora_request_for("router")
    else:
        request, _ = weight_index.lora_request_for(None)
    system = router_system_prompt()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "what do you see right now?"},
        {"role": "assistant", "content": '{"index": "vision_scene", "use_vision": true}'},
        {"role": "user", "content": text},
    ]
    reply = None
    try:
        reply = llama_chat(messages, lora=request, max_tokens=40, temperature=0.0, timeout=120)
    except Exception:
        reply = None
    parsed = _parse_route_json(reply)
    kw = keyword_route(text)
    if parsed is None:
        kw["router_reply"] = reply
        return kw
    parsed["method"] = "model"
    parsed["router_reply"] = reply
    # The tiny model can miss obvious camera/overlay questions; trust clear keywords.
    if kw["use_vision"] and not parsed["use_vision"]:
        parsed["use_vision"] = True
        if parsed["index"] == "general" and kw["index"] in ("vision_scene", "vision_overlay"):
            parsed["index"] = kw["index"]
            parsed["method"] = "model+keywords"
    if kw["index"] == "vision_overlay" and parsed["index"] in ("general", "vision_scene"):
        parsed["index"] = "vision_overlay"
        parsed["use_vision"] = True
        parsed["method"] = "model+keywords"
    return parsed




# ---------------------------------------------------------------- auto index creation
# Deterministic, zero-latency classification so routing stays snappy on the TX1.
# Optional: set AGENT_AUTO_INDEX_LLM=1 to let the local router suggest an id,
# with this deterministic path as the fallback.

STOPWORDS = set([
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "to", "of", "in",
    "on", "at", "for", "from", "by", "with", "about", "into", "over", "after",
    "before", "is", "are", "was", "were", "be", "been", "being", "am", "do",
    "does", "did", "doing", "can", "could", "would", "should", "will", "shall",
    "may", "might", "must", "i", "me", "my", "we", "our", "you", "your", "it",
    "its", "this", "that", "these", "those", "there", "here", "what", "which",
    "who", "whom", "whose", "why", "how", "when", "where", "please", "just",
    "very", "really", "also", "too", "any", "some", "all", "not", "no", "yes",
    "ok", "okay", "hi", "hey", "hello", "thanks", "thank", "tell", "say",
    "said", "know", "think", "want", "need", "like", "get", "got", "make",
    "let", "lets", "us", "me", "now", "right", "currently", "still", "again",
    "up", "down", "out", "off", "than", "as", "have", "has", "had", "having",
])

CHITCHAT_PHRASES = set([
    "hi", "hello", "hey", "thanks", "thank you", "thank you so much", "ok",
    "okay", "yes", "no", "bye", "goodbye", "good morning", "good night",
    "good evening", "good afternoon", "how are you", "how are you doing",
    "how's it going", "hows it going", "what's up", "whats up", "sup", "yo",
    "who are you", "what is your name", "what's your name", "whats your name",
    "tell me a joke", "cool", "nice", "great", "sure", "fine", "alright",
    "good", "lol", "haha", "what can you do", "help", "never mind",
    "nevermind", "sounds good", "got it", "see you", "later",
])

CHITCHAT_WORDS = set([
    "hi", "hello", "hey", "thanks", "thank", "ok", "okay", "yes", "no", "bye",
    "goodbye", "morning", "night", "evening", "afternoon", "cool", "nice",
    "great", "sure", "fine", "alright", "lol", "haha", "sup", "yo", "please",
    "good", "well", "doing", "going",
])

GENERIC_TOPIC_WORDS = set([
    "joke", "jokes", "weather", "time", "date", "day", "today", "name",
    "story", "help", "question", "questions", "thing", "things", "stuff",
    "something", "anything", "everything", "one", "way", "bit", "lot",
])

WEAK_NOUNS = set([
    "machine", "machines", "device", "part", "parts", "item", "items",
    "object", "objects", "area", "side", "top", "bottom", "left",
])

# Everyday objects a camera question may name. These are not a new task domain
# by themselves when the request already matches vision/overlay/robot.
GENERIC_SCENE_OBJECTS = set([
    "cup", "cups", "bottle", "bottles", "chair", "chairs", "person",
    "people", "laptop", "phone", "book", "books", "keyboard", "mouse",
    "dog", "cat", "car", "box", "boxes", "bag", "door", "window",
    "screen", "monitor", "mug", "pen", "pencil", "hand", "hands",
    "path", "ahead", "clear", "obstacle", "obstacles", "blocking", "blocked",
    "way", "distance", "far", "close", "closer", "left", "right", "center",
    "middle", "floor", "ground", "wall", "ceiling", "move", "moved", "moving",
    "motion", "zoom", "corridor", "space", "free", "safe", "hazard", "changed",
    "nearby", "nearest", "closest", "couch", "sofa", "bed", "lamp", "shelf",
    "cabinet", "counter", "sink", "stove", "fridge", "tv", "remote", "fan",
])

TASK_LABELS = {
    "inspect": "inspection",
    "inspecting": "inspection",
    "inspection": "inspection",
    "calibrate": "calibration",
    "calibrating": "calibration",
    "calibration": "calibration",
    "check": "check",
    "checking": "check",
    "diagnose": "diagnosis",
    "diagnosing": "diagnosis",
    "diagnosis": "diagnosis",
    "measure": "measurement",
    "measuring": "measurement",
    "measurement": "measurement",
    "align": "alignment",
    "alignment": "alignment",
    "tune": "tuning",
    "tuning": "tuning",
    "setup": "setup",
    "configure": "setup",
    "configuration": "setup",
    "program": "programming",
    "programming": "programming",
    "solder": "soldering",
    "soldering": "soldering",
    "soldered": "soldering",
}

STARTER_KEYWORDS = {
    "general": [
        "hello", "thanks", "joke", "weather", "conversation", "chat",
    ],
    "vision_scene": [
        "see", "seeing", "look", "looking", "camera", "video", "frame", "view",
        "detect", "detected", "object", "objects", "visible", "scene", "watch",
        "picture", "image", "desk", "table", "room", "text", "sign", "color",
        "wearing", "holding", "front",
    ],
    "vision_overlay": [
        "highlight", "point", "circle", "arrow", "draw", "overlay", "mark",
        "label", "locate", "where",
    ],
    "robot_control": [
        "drive", "move", "turn", "stop", "forward", "backward", "reverse",
        "motor", "motors", "wheel", "wheels", "rotate", "navigate", "steer",
        "gripper", "grip", "arm", "speed",
    ],
}

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9]*")


def _normalize_utterance(text):
    t = (text or "").strip().lower()
    t = re.sub(r"[^a-z0-9'\s]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _stem(word):
    w = (word or "").lower()
    for suf in ("ing", "ed", "es"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[:-len(suf)]
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _tokens(text):
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


def is_chitchat(text):
    norm = _normalize_utterance(text)
    if not norm:
        return True
    if norm in CHITCHAT_PHRASES:
        return True
    toks = _tokens(norm)
    if not toks:
        return True
    content = []
    for t in toks:
        if t in STOPWORDS or t in CHITCHAT_WORDS:
            continue
        content.append(t)
    if not content:
        return True
    if all(t in GENERIC_TOPIC_WORDS or t in CHITCHAT_WORDS for t in content):
        return True
    # Very short generic questions with no domain noun.
    if len(toks) <= 2 and all(
        t in STOPWORDS or t in CHITCHAT_WORDS or t in GENERIC_TOPIC_WORDS or t in ("what", "why", "how", "huh")
        for t in toks
    ):
        return True
    return False


def _starter_vocab():
    vocab = set()
    for words in STARTER_KEYWORDS.values():
        for w in words:
            vocab.add(w)
            vocab.add(_stem(w))
    for w in VISION_WORDS + OVERLAY_WORDS + ROBOT_WORDS:
        for part in w.split():
            vocab.add(part)
            vocab.add(_stem(part))
    return vocab


def content_tokens(text):
    out = []
    for t in _tokens(text):
        if t in STOPWORDS or t in CHITCHAT_WORDS or len(t) < 3:
            continue
        if t in GENERIC_TOPIC_WORDS:
            continue
        out.append(t)
    return out


def distinctive_tokens(text):
    vocab = _starter_vocab()
    out = []
    seen = set()
    for t in content_tokens(text):
        st = _stem(t)
        if t in vocab or st in vocab:
            continue
        if t in WEAK_NOUNS or st in WEAK_NOUNS:
            continue
        if t in seen or st in seen:
            continue
        seen.add(t)
        seen.add(st)
        out.append(t)
    return out


def _index_keyword_set(entry):
    words = set()
    index_id = str(entry.get("id") or "")
    for part in re.split(r"[_\-\s]+", index_id.lower()):
        if part:
            words.add(part)
            words.add(_stem(part))
    for kw in entry.get("keywords") or []:
        for part in str(kw).lower().split():
            words.add(part)
            words.add(_stem(part))
    for part in _tokens(entry.get("description") or ""):
        if part not in STOPWORDS and len(part) >= 3:
            words.add(part)
            words.add(_stem(part))
    starter = STARTER_KEYWORDS.get(entry.get("id"))
    if starter:
        for w in starter:
            words.add(w)
            words.add(_stem(w))
    return words


def _similarity(tokens, entry):
    if not tokens:
        return 0.0
    keys = _index_keyword_set(entry)
    if not keys:
        return 0.0
    hits = 0
    for t in tokens:
        st = _stem(t)
        if t in keys or st in keys:
            hits += 1
            continue
        for k in keys:
            if len(st) >= 4 and len(k) >= 4 and (st in k or k in st):
                hits += 1
                break
    return float(hits) / float(len(tokens))


def _best_existing(tokens, entries, auto_only=False):
    best = None
    best_score = 0.0
    for entry in entries:
        if entry.get("id") in weight_index.UNROUTED:
            continue
        if auto_only and not entry.get("auto_created"):
            continue
        score = _similarity(tokens, entry)
        if score > best_score:
            best_score = score
            best = entry
    return best, best_score


def _task_label(text):
    for t in _tokens(text):
        if t in TASK_LABELS:
            return TASK_LABELS[t]
    return ""


def propose_index_id(text, tokens=None):
    if tokens is None:
        tokens = distinctive_tokens(text)
    nouns = []
    for t in tokens:
        if t in TASK_LABELS and TASK_LABELS[t] == t:
            # keep domain-like task words such as soldering as nouns too
            nouns.append(t)
        elif t not in TASK_LABELS:
            nouns.append(_stem(t) if len(_stem(t)) >= 3 else t)
    # Prefer original distinctive order, deduped.
    clean_nouns = []
    for n in nouns:
        n = re.sub(r"[^a-z0-9]+", "", n.lower())
        if n and n not in clean_nouns:
            clean_nouns.append(n)
    task = _task_label(text)
    parts = []
    if clean_nouns and task and task not in clean_nouns:
        parts = clean_nouns[:2] + [task]
    elif clean_nouns:
        parts = clean_nouns[:3]
    elif task:
        parts = [task]
    else:
        parts = ["task"]
    index_id = "_".join(parts)
    index_id = weight_index.re_sub_underscores(index_id)
    if len(index_id) > 32:
        index_id = index_id[:32].rstrip("_")
    return index_id or "task"


def _visual_request(text):
    return (
        _has_word(text, VISION_WORDS)
        or _has_word(text, OVERLAY_WORDS)
        or _has_word(text, ["inspect", "inspection", "pcb", "board", "solder", "soldering", "camera"])
    )


def _system_prompt_for(index_id, visual):
    topic = index_id.replace("_", " ")
    prompt = (
        "You are the %s specialist of a Jetson TX1 robot. "
        "Answer briefly and practically about %s, in one to three sentences."
        % (topic, topic)
    )
    if visual:      # short, see STARTER_INDICES
        prompt += " Say only what you can see in the live camera picture."
    return prompt


def _maybe_llm_proposal(text):
    """Optional local-LLM suggestion. Disabled unless AGENT_AUTO_INDEX_LLM=1."""
    if os.environ.get("AGENT_AUTO_INDEX_LLM", "0") != "1":
        return None
    system = (
        "Propose a new skill index for this user request. "
        'Reply with only JSON: {"id": "snake_case", "description": "...", "keywords": ["..."]}'
    )
    try:
        reply = llama_chat(
            [{"role": "system", "content": system}, {"role": "user", "content": text}],
            max_tokens=80,
            temperature=0.0,
            timeout=20,
        )
    except Exception:
        return None
    m = re.search(r"\{.*?\}", reply or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    idx = obj.get("id")
    if not isinstance(idx, str) or not idx.strip():
        return None
    kws = obj.get("keywords") if isinstance(obj.get("keywords"), list) else []
    desc = obj.get("description") if isinstance(obj.get("description"), str) else ""
    return {"id": idx.strip(), "description": desc.strip(), "keywords": kws}



FOLLOWUP_PHRASES = set([
    "try again", "again", "do it", "do that", "do it again", "redo", "retry",
    "closer", "close", "yes", "no", "thanks", "thank you", "ok", "okay",
    "move it left", "move it right", "a bit higher", "a bit lower", "a bit left",
    "a bit right", "higher", "lower", "more", "less", "almost", "not quite",
    "that is close", "thats close", "go on", "continue", "keep going", "once more",
    "one more time", "same again", "fix it", "adjust it", "nope", "yep", "yeah",
])

FOLLOWUP_WORDS = set([
    "close", "closer", "closest", "quite", "try", "retry", "redo", "again",
    "almost", "bit", "slightly", "little", "more", "less", "left", "right",
    "higher", "lower", "bigger", "smaller", "larger", "move", "shift",
    "nudge", "adjust", "off", "wrong", "perfect", "better", "worse", "once",
    "time", "same", "still", "exactly", "spot", "there", "here", "it",
    "that", "this", "one", "fix", "correct", "correction", "refine", "tweak",
    "up", "down", "little", "much", "too", "far", "near", "onto", "on",
    "not", "but", "please", "yes", "no", "thanks", "thank", "ok", "okay",
    "yep", "nope", "yeah", "continue", "keep", "going", "go", "do", "done",
])


def is_followup(text):
    """Short conversational refinement that refers to the previous turn."""
    raw = (text or "").strip()
    if not raw or raw.startswith("/"):
        return False
    norm = _normalize_utterance(raw)
    if not norm:
        return False
    # Direct questions ("what is that?", "what is on the left?") are not follow-up refinements.
    for qlead in ("what ", "whats ", "what's ", "where ", "wheres ", "where's ", "who ", "how far", "is there ", "are there ", "is the ", "did "):
        if norm.startswith(qlead):
            return False
    if norm in FOLLOWUP_PHRASES or norm in CHITCHAT_PHRASES:
        return True
    toks = _tokens(norm)
    if not toks or len(toks) > 16:
        return False
    cue = False
    joined = " " + norm + " "
    for phrase in ("try again", "not quite", "close but", "a bit", "once more", "do it", "do that"):
        if (" " + phrase + " ") in joined:
            cue = True
            break
    leftover = []
    for t in toks:
        st = _stem(t)
        if t in FOLLOWUP_WORDS or st in FOLLOWUP_WORDS or t in STOPWORDS or t in CHITCHAT_WORDS:
            if t in ("try", "again", "closer", "close", "quite", "adjust", "nudge", "retry", "redo"):
                cue = True
            continue
        leftover.append(t)
    if leftover:
        return False
    # All words are refinement / conversational. Treat as follow-up when short.
    return True


def previous_conversation_index():
    active = weight_index.get_active() or {}
    idx = active.get("id")
    if not idx or idx == "general" or idx in weight_index.UNROUTED:
        return None
    if weight_index.get_index(idx) is None:
        return None
    return idx


def apply_auto_index(text, decision):
    """Decide existing match vs chitchat vs new auto index.

    Mutates/returns a decision dict and adds:
      auto_created_index, auto_created_id, auto_created_description
    """
    decision = dict(decision or {})
    decision["auto_created_index"] = False
    decision["auto_created_id"] = None
    decision["auto_created_description"] = None

    entries = weight_index.list_indices()
    ids = [e.get("id") for e in entries]
    distinctive = distinctive_tokens(text)
    kw_early = keyword_route(text)
    # What a person said belongs to an index they made goes there, whatever the words look like.
    mine = [e for e in entries if e.get("by_hand")]
    norm = normalize_route_text(text) if mine else ""
    said = [x.get("target_index") for x in _router_records() if x.get("corrected") and not x.get("excluded") and x.get("norm") == norm] if norm else []
    for e in mine:
        if said and said[-1] == e["id"]:
            decision.update(index=e["id"], use_vision="camera" in (e.get("tools") or []) or bool(kw_early.get("use_vision")), method="taught")
            weight_index.note_usage(e["id"])
            return decision
    # Explicit drawing / overlay requests always stay on vision_overlay instead of
    # spawning bogus auto-indices like "produce_json_small".
    if kw_early.get("index") == "vision_overlay":
        decision["index"] = "vision_overlay"
        decision["use_vision"] = True
        if decision.get("method") not in ("model", "model+keywords", "manual"):
            decision["method"] = "keywords"
        weight_index.note_usage("vision_overlay")
        return decision

    # What he knows about himself.
    about = training_sets.ABOUT
    if about in ids and not kw_early.get("use_vision") and not is_chitchat(text) and training_sets.about_question(text):
        decision.update(index=about, use_vision=False, method="keywords")
        weight_index.note_usage(about)
        return decision

    # A question about the picture gets the picture, and never a topic of its own: a new topic has
    # learned nothing. Only a camera topic that has been trained is a better place for it.
    if kw_early.get("index") == "vision_scene" and not is_followup(text):
        topic, score = _best_existing(distinctive or content_tokens(text), [e for e in entries if e.get("auto_created") or e.get("by_hand")])
        trained = topic is not None and score >= 0.34 and "camera" in (topic.get("tools") or []) and lora_trainer.current_lora(topic["id"])
        decision.update(index=topic["id"] if trained else "vision_scene", use_vision=True)
        if decision.get("method") not in ("model", "model+keywords", "manual"):
            decision["method"] = "keywords"
        weight_index.note_usage(decision["index"])
        return decision

    # Short follow-ups / refinements stay on the previous non-general index
    # instead of minting something like "close_quite_try".
    # Never let a clear visual question (e.g. "what is on the left?") be
    # hijacked onto a non-visual index with use_vision=False.
    prev = previous_conversation_index()
    if prev and is_followup(text):
        prev_entry = weight_index.get_index(prev) or {}
        prev_visual = prev in ("vision_overlay", "vision_scene")
        if not kw_early.get("use_vision") or prev_visual:
            decision["index"] = prev
            if prev_visual or kw_early.get("use_vision"):
                decision["use_vision"] = True
            decision["method"] = "followup"
            weight_index.note_usage(prev)
            return decision

    starter_early = kw_early.get("index") in ("vision_scene", "vision_overlay", "robot_control")
    if starter_early and distinctive and all(
        t in GENERIC_SCENE_OBJECTS or _stem(t) in GENERIC_SCENE_OBJECTS for t in distinctive
    ):
        distinctive = []

    # (b) chitchat / generic small talk stays in general, unless it clearly
    # matched a non-general index already via keywords.
    if is_chitchat(text) and not distinctive:
        if decision.get("index") not in ("vision_scene", "vision_overlay", "robot_control"):
            fallback = "general" if "general" in ids else (ids[0] if ids else "general")
            decision["index"] = fallback
            decision["use_vision"] = False
            decision["method"] = decision.get("method") or "chitchat"
        return decision

    # Match against auto-created / custom indices first so later related
    # requests reuse the minted index instead of creating duplicates.
    best_auto, auto_score = _best_existing(distinctive or content_tokens(text), entries, auto_only=True)
    if best_auto is not None and auto_score >= 0.34:
        decision["index"] = best_auto["id"]
        decision["method"] = "auto_index_reuse"
        if "camera" in (best_auto.get("tools") or []) or _visual_request(text):
            decision["use_vision"] = True
        weight_index.note_usage(best_auto["id"], distinctive)
        return decision

    # Also reuse a custom (non-starter, non-auto) index on keyword overlap.
    custom = []
    starters = set(["general", "vision_scene", "vision_overlay", "robot_control"]) | set(weight_index.UNROUTED)
    for e in entries:
        if e.get("id") not in starters and not e.get("auto_created"):
            custom.append(e)
    best_custom, custom_score = _best_existing(distinctive or content_tokens(text), custom, auto_only=False)
    if best_custom is None or custom_score < 0.5:       # the model chose one that a person made, and the words agree a little
        best_custom = next((e for e in mine if e["id"] == decision.get("index") and _similarity(distinctive or content_tokens(text), e) > 0), None)
    if best_custom is not None:
        if best_custom["id"] != decision.get("index"):
            decision["method"] = "keywords"
        decision["index"] = best_custom["id"]
        if "camera" in (best_custom.get("tools") or []):
            decision["use_vision"] = True
        weight_index.note_usage(best_custom["id"], None if best_custom.get("by_hand") else distinctive)
        return decision

    kw = keyword_route(text)
    starter_hit = kw.get("index") in ("vision_scene", "vision_overlay", "robot_control")

    # A camera/robot request that only names an everyday object stays on that
    # starter index instead of minting something like "cup".
    if starter_hit and distinctive and all(
        t in GENERIC_SCENE_OBJECTS or _stem(t) in GENERIC_SCENE_OBJECTS for t in distinctive
    ):
        distinctive = []

    # (a) strong starter match and no uncovered domain tokens.
    if starter_hit and not distinctive:
        decision["index"] = kw["index"]
        decision["use_vision"] = bool(kw.get("use_vision")) or bool(decision.get("use_vision"))
        if decision.get("method") not in ("model", "model+keywords", "manual"):
            decision["method"] = "keywords"
        weight_index.note_usage(decision["index"])
        return decision

    # If the model/keywords already picked a non-general index and there is
    # no distinctive uncovered topic, keep that choice.
    if not distinctive:
        if decision.get("index") and decision.get("index") != "general":
            weight_index.note_usage(decision.get("index"))
            return decision
        fallback = "general" if "general" in ids else (ids[0] if ids else "general")
        decision["index"] = fallback
        decision["method"] = decision.get("method") or "keywords"
        return decision

    # (c) real domain request not covered by existing indices.
    # Guard: merge into a similar auto index even at a slightly lower score
    # when any distinctive token overlaps.
    if best_auto is not None and auto_score > 0.0:
        decision["index"] = best_auto["id"]
        decision["method"] = "auto_index_reuse"
        if "camera" in (best_auto.get("tools") or []) or _visual_request(text):
            decision["use_vision"] = True
        weight_index.note_usage(best_auto["id"], distinctive)
        return decision

    if weight_index.count_auto_indices() >= weight_index.MAX_AUTO_INDICES:
        # Cap reached: do not mint more. Prefer closest auto index, else general.
        if best_auto is not None and auto_score > 0.0:
            decision["index"] = best_auto["id"]
            decision["method"] = "auto_index_cap"
            return decision
        fallback = "general" if "general" in ids else (ids[0] if ids else "general")
        decision["index"] = fallback
        decision["method"] = "auto_index_cap"
        decision["auto_index_capped"] = True
        return decision

    proposed = propose_index_id(text, distinctive)
    suggestion = _maybe_llm_proposal(text)
    description = "Task requests about %s." % proposed.replace("_", " ")
    keywords = list(distinctive)
    task = _task_label(text)
    if task and task not in keywords:
        keywords.append(task)
    if suggestion:
        proposed = suggestion.get("id") or proposed
        if suggestion.get("description"):
            description = suggestion["description"]
        for kwrd in suggestion.get("keywords") or []:
            if isinstance(kwrd, str) and kwrd.strip():
                keywords.append(kwrd.strip().lower())

    # If proposed id already exists, reuse it.
    existing = weight_index.get_index(weight_index._slug(proposed).replace("-", "_"))
    if existing is not None:
        decision["index"] = existing["id"]
        decision["method"] = "auto_index_reuse"
        weight_index.note_usage(existing["id"], keywords)
        return decision

    visual = _visual_request(text)
    overlay_hint = ""
    if visual:
        overlay_hint = "Draw boxes, circles, arrows, or labels on the live video when pointing helps."
    entry = weight_index.create_index(
        proposed,
        description=description,
        keywords=keywords,
        system_prompt=_system_prompt_for(proposed, visual),
        overlay_hint=overlay_hint,
        tools=["camera"] if visual else [],
        auto_created=True,
        source_prompt=text,
    )
    decision["index"] = entry["id"]
    decision["use_vision"] = bool(visual) or bool(decision.get("use_vision"))
    decision["method"] = "auto_index"
    decision["auto_created_index"] = True
    decision["auto_created_id"] = entry["id"]
    decision["auto_created_description"] = entry.get("description") or description
    weight_index.note_usage(entry["id"])
    return decision

def _detections_text(detections):
    if isinstance(detections, dict) and detections.get("trt_context"):
        return str(detections.get("trt_context"))
    if detections is None:
        return "Camera detections are unavailable."
    if isinstance(detections, dict):
        status = detections.get("status") or ""
        dets = detections.get("detections") or []
    else:
        status = ""
        dets = detections
    if not dets:
        if status and status != "ok":
            return "Camera detector status: %s. No object list available." % status
        return "The camera detector currently sees no recognized objects."
    counts = {}
    order = []
    for d in dets:
        label = d.get("label", "object") if isinstance(d, dict) else str(d)
        if label not in counts:
            order.append(label)
        counts[label] = counts.get(label, 0) + 1
    parts = []
    for label in order:
        n = counts[label]
        parts.append("%d %s" % (n, label) if n > 1 else label)
    return "Objects detected by the camera right now: " + ", ".join(parts) + "."


def _image_data_uri(image_jpeg):
    if not image_jpeg:
        return None
    b64 = base64.b64encode(image_jpeg).decode("ascii")
    return "data:image/jpeg;base64," + b64



# ---------------------------------------------------------------- conversation context
# Pack as many recent plain-text history turns as fit in llama-server's n_ctx.
# Old turns never carry images; only the current user message gets the live frame.

IMAGE_TOKEN_RESERVE = int(os.environ.get("AGENT_IMAGE_TOKENS", "640"))
CONTEXT_SAFETY_TOKENS = 96
CLOUD_HISTORY_TOKEN_BUDGET = 24000
_CTX_CACHE = {"n_ctx": None, "ts": 0.0, "source": ""}


def estimate_tokens(text):
    """Conservative, zero-latency token estimate (overestimates typical text)."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return max(1, len(text) // 3) + 6


def _env_ctx():
    raw = (os.environ.get("LLAMA_CTX") or "").strip()
    try:
        n = int(raw)
        if n > 0:
            return n
    except ValueError:
        pass
    return 4096


def llama_context_size(force=False):
    """Active n_ctx: llama-server /props when reachable, else LLAMA_CTX, else 4096."""
    now = time.time()
    if not force and _CTX_CACHE["n_ctx"] and now - _CTX_CACHE["ts"] < 30:
        return _CTX_CACHE["n_ctx"]
    n_ctx = None
    source = ""
    try:
        req = urllib.request.Request(LLAMA_URL + "/props")
        with urllib.request.urlopen(req, timeout=2) as resp:
            props = json.loads(resp.read().decode("utf-8", "replace"))
        cand = None
        if isinstance(props, dict):
            dgs = props.get("default_generation_settings")
            if isinstance(dgs, dict):
                cand = dgs.get("n_ctx")
            if cand is None:
                cand = props.get("n_ctx")
        if cand is not None and int(cand) > 0:
            n_ctx = int(cand)
            source = "props"
    except Exception:
        n_ctx = None
    if n_ctx is None:
        n_ctx = _env_ctx()
        source = "LLAMA_CTX" if (os.environ.get("LLAMA_CTX") or "").strip() else "default"
    _CTX_CACHE["n_ctx"] = n_ctx
    _CTX_CACHE["ts"] = now
    _CTX_CACHE["source"] = source
    return n_ctx


def context_size_source():
    llama_context_size()
    return _CTX_CACHE.get("source") or ""


def history_text(h):
    """Plain text of a history entry. Drops any image parts from old turns."""
    if not isinstance(h, dict):
        return ""
    val = h.get("text")
    if val is None:
        val = h.get("content")
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for p in val:
            if isinstance(p, dict) and p.get("type") == "text" and p.get("text"):
                parts.append(str(p.get("text")))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return ""


FACTS = [lambda: "", lambda reply: reply]       # how the robot is right now, for the local model; and what it says about that, put right. Set by agent_server.py


def history_messages(history):
    out = []
    history = [h for h in history or [] if isinstance(h, dict)]
    for n, h in enumerate(history):
        if h.get("role") not in ("user", "assistant"):
            continue
        # Commands were answered by his software, about how he was at that moment ("E-stop is active."). A small model repeats that as if it were so now
        if h.get("index") == "robot_control" or (h["role"] == "user" and n + 1 < len(history) and history[n + 1].get("role") == "assistant"
                                                 and history[n + 1].get("index") == "robot_control"):
            continue
        txt = history_text(h).strip()
        if not txt:
            continue
        out.append({"role": h["role"], "content": txt})
    return out


def pack_history(history, budget_tokens):
    """Most recent history turns that fit in budget_tokens, chronological order."""
    items = history_messages(history)
    chosen = []
    used = 0
    for msg in reversed(items):
        cost = estimate_tokens(msg["content"])
        if used + cost > budget_tokens:
            if not chosen and budget_tokens > 24:
                keep = (budget_tokens - 6) * 3
                if keep > 0:
                    chosen.append({"role": msg["role"], "content": msg["content"][-keep:]})
            break
        chosen.append(msg)
        used += cost
    chosen.reverse()
    # Start on a user turn when possible so roles alternate naturally.
    if len(chosen) > 1 and chosen[0]["role"] == "assistant":
        chosen = chosen[1:]
    return chosen


def history_token_budget(n_ctx, fixed_texts, max_tokens, has_image):
    reserved = 0
    for t in fixed_texts:
        reserved += estimate_tokens(t)
    reserved += int(max_tokens or 0)
    reserved += CONTEXT_SAFETY_TOKENS
    if has_image:
        reserved += IMAGE_TOKEN_RESERVE
    return max(0, int(n_ctx) - reserved)


def is_context_overflow(err):
    low = str(err or "").lower()
    if "context" in low and ("exceed" in low or "too long" in low or "larger" in low or "size" in low):
        return True
    return "exceed_context" in low or "n_ctx" in low


def _drop_oldest_half(msgs):
    if not msgs:
        return []
    keep = len(msgs) // 2
    out = msgs[len(msgs) - keep:] if keep else []
    if len(out) > 1 and out[0]["role"] == "assistant":
        out = out[1:]
    return out


_BACK_RE = re.compile(r"\b(?:it|its|it's|they|them|their|those|these|he|she|him|her|else|again|other|what about|how about|you said|you meant)\b", re.I)


def _refers_back(text):
    """Whether a camera question makes sense only with the exchange before it ("what color is it?")."""
    return bool(_BACK_RE.search(text or "")) or is_followup(text)


def execute(text, index_id, use_vision, detections=None, history=None, image_jpeg=None, vlm_mode=None):
    """Pass 2: switch to the index weights and answer."""
    is_vlm = VLM_MODE if vlm_mode is None else bool(vlm_mode)
    entry = weight_index.get_index(index_id) or weight_index.get_active() or {}
    index_id = entry.get("id", index_id)
    swap = weight_index.apply_index_weights(index_id)
    request, _ = weight_index.lora_request_for(index_id)

    system = entry.get("system_prompt") or "You are a helpful local assistant. Answer briefly."
    if index_id != "vision_overlay":
        now = FACTS[0]()
        system += "\n" + now if now else ""
    messages = [{"role": "system", "content": system}]
    fewshot = weight_index.few_shot_messages(index_id, 3, text)

    sg_text = ""
    if isinstance(detections, dict) and detections.get("scene_graph"):
        sg_text = str(detections.get("scene_graph") or "").strip()

    data_uri = _image_data_uri(image_jpeg) if (is_vlm and use_vision) else None
    if data_uri:
        # Old answers describe old pictures, and a model this small repeats them instead of looking.
        history = history_messages(history)[-2:] if _refers_back(text) else []
        if index_id != "vision_overlay":
            fewshot = []
    messages.extend(fewshot)
    if data_uri:
        user_text = text
        det_list = (detections or {}).get("detections") if isinstance(detections, dict) else detections
        if sg_text:
            user_text = user_text + "\n" + sg_text
        if det_list or (isinstance(detections, dict) and detections.get("trt_context")):
            user_text = user_text + "\n[" + _detections_text(detections) + "]"
        user_content = [
            {"type": "image_url", "image_url": {"url": data_uri}},
            {"type": "text", "text": user_text},
        ]
    else:
        user_content = text
        if use_vision:
            if sg_text:
                user_content = user_content + "\n" + sg_text
            user_content = user_content + "\n[" + _detections_text(detections) + "]"
        elif isinstance(detections, dict) and detections.get("trt_context"):
            user_content = user_content + "\n[" + _detections_text(detections) + "]"

    user_msg = {"role": "user", "content": user_content}
    use_grammar = None
    if index_id == "vision_overlay" and os.environ.get("AGENT_DRAW_GRAMMAR", "1") != "0":
        use_grammar = DRAWING_GBNF

    max_tokens = 220
    fixed = [system]
    for m in messages[1:]:
        fixed.append(m.get("content") if isinstance(m.get("content"), str) else "")
    fixed.append(user_text_for_budget(user_content, text))
    n_ctx = llama_context_size()
    budget = history_token_budget(n_ctx, fixed, max_tokens, bool(data_uri))
    hist_msgs = pack_history(history, budget)

    raw_reply = None
    overflow_retries = 0
    while True:
        attempt = [messages[0]] + messages[1:] + hist_msgs + [user_msg]
        try:
            raw_reply = llama_chat(attempt, lora=request, max_tokens=max_tokens, temperature=0.4, grammar=use_grammar)
            break
        except RuntimeError as e:
            if hist_msgs and overflow_retries < 4 and is_context_overflow(e):
                hist_msgs = _drop_oldest_half(hist_msgs)
                overflow_retries += 1
                continue
            raise
    reply, overlays, cleared = parse_overlays_ex(raw_reply)
    reply = FACTS[1](reply)
    swap = dict(swap or {})
    swap["raw_reply"] = raw_reply
    swap["clear_overlay"] = cleared
    swap["context_messages"] = len(hist_msgs) + 1
    swap["history_messages_used"] = len(hist_msgs)
    swap["context_size"] = n_ctx
    swap["context_overflow_retries"] = overflow_retries
    return reply, swap, overlays


def user_text_for_budget(user_content, text):
    if isinstance(user_content, list):
        parts = []
        for p in user_content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
        return "\n".join(parts)
    if isinstance(user_content, str):
        return user_content
    return text or ""


def ask_grok(text, detections=None, use_vision=False, history=None, image_jpeg=None, model=None):
    """Explicit-only cloud call. Caller must have checked wants_grok()."""
    key = get_provider_key("grok")
    if not key:
        raise RuntimeError(_missing_key_error("grok"))
    system = (
        "You are helping a small robot running on a Jetson TX1. "
        "Answer briefly and practically."
    )
    if use_vision:
        system = system + "\n" + OVERLAY_INSTRUCTIONS
    messages = [{"role": "system", "content": system}]
    grok_hist = pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)
    messages.extend(grok_hist)

    data_uri = _image_data_uri(image_jpeg) if use_vision else None
    if data_uri:
        user_text = text
        det_list = (detections or {}).get("detections") if isinstance(detections, dict) else detections
        if det_list:
            user_text += "\n[" + _detections_text(detections) + "]"
        content = [
            {"type": "image_url", "image_url": {"url": data_uri}},
            {"type": "text", "text": user_text},
        ]
        if not model:
            model = resolve_call_model("grok", with_image=True)
    else:
        content = text
        if use_vision:
            content += "\n[" + _detections_text(detections) + "]"
        if not model:
            model = resolve_call_model("grok", with_image=False)

    messages.append({"role": "user", "content": content})
    data = {"model": model, "messages": messages, "temperature": 0.3}
    result = _post_json(XAI_URL, data, headers={"Authorization": "Bearer " + key}, timeout=240)
    raw_reply = result["choices"][0]["message"]["content"]
    return parse_overlays(raw_reply)


def _get_anthropic_key():
    key = get_provider_key("claude")
    if key:
        return key
    raise RuntimeError(_missing_key_error("claude"))


def ask_claude(text, detections=None, use_vision=False, history=None, image_jpeg=None, model=None):
    """Explicit-only Anthropic Messages API call. Caller must have checked wants_claude()."""
    key = _get_anthropic_key()
    attach_img = bool(image_jpeg)
    system = (
        "You are helping a small robot running on a Jetson TX1. "
        "Answer briefly and practically."
    )
    if use_vision or attach_img:
        system = system + "\n" + OVERLAY_INSTRUCTIONS

    messages = []
    claude_hist = pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)
    for h in claude_hist:
        role = h["role"]
        content_str = h["content"]
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] = messages[-1]["content"] + "\n" + content_str
        else:
            messages.append({"role": role, "content": content_str})
    if messages and messages[0]["role"] != "user":
        messages = messages[1:]

    user_text = text
    det_list = (detections or {}).get("detections") if isinstance(detections, dict) else detections
    if det_list:
        user_text += "\n[" + _detections_text(detections) + "]"
    elif use_vision and not attach_img:
        user_text += "\n[" + _detections_text(detections) + "]"

    if attach_img:
        b64 = base64.b64encode(image_jpeg).decode("ascii")
        user_content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": b64,
                },
            },
            {"type": "text", "text": user_text},
        ]
    else:
        user_content = user_text

    if messages and messages[-1]["role"] == "user":
        messages.append({"role": "assistant", "content": "Understood."})
    messages.append({"role": "user", "content": user_content})

    # No "temperature": Claude 4.7 and later return 400 for a non-default value.
    data = {
        "model": model or resolve_call_model("claude"),
        "max_tokens": 512,
        "system": system,
        "messages": messages,
    }
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    result = _post_json(ANTHROPIC_URL, data, headers=headers, timeout=60)
    blocks = result.get("content") or []
    parts = []
    for b in blocks:
        if isinstance(b, dict) and b.get("type") == "text" and b.get("text"):
            parts.append(b["text"])
    raw_reply = "\n".join(parts).strip()
    if not raw_reply:
        raise RuntimeError("unexpected Anthropic reply: %s" % str(result)[:200])
    return parse_overlays(raw_reply)


def handle_chat(text, *args, **kw):
    """Full loop. Returns a dict suitable for JSON. Asks an API only if this message says so."""
    named = dict(zip(("ask_grok_flag", "index_override", "detections", "history", "image_jpeg", "vlm_mode", "ask_claude_flag"), args), **kw)
    if explicit_external_provider(text, *[named.get(k) for k in ("ask_grok_flag", "ask_claude_flag", "ask_api_flag", "provider")]) is None:
        return _handle_chat(text, *args, **kw)
    LAST_FINISH.reason = None
    with api_use.asked("Your question in the chat") as sent:
        got = dict(_handle_chat(text, *args, **kw))
        got["sent"] = api_use.in_words(sent)
        got.update(learn_answer(strip_slash_command((text or "").strip()) or "What do you see?", got, named.get("image_jpeg"), named.get("history")))
        return got


LEAN = re.compile(r"\b(?:it|its|that|this|those|these|they|them|he|she|him|her|there|one|ones|again|more|else|instead|same|yes|no|before|now|today|tonight|currently)\b", re.I)


def learn_answer(question, got, image_jpeg, history):
    """An API is asked to teach him, not just to answer: keep its answer as a lesson of the index it belongs to.

    From then on the local model gets it as an example for questions like it, and trains on it. Not kept: failures, and
    questions that mean nothing without the talk before them or only for now, because then the lesson would be wrong."""
    reply, index_id = (got.get("reply") or "").strip(), got.get("index")
    entry = weight_index.get_index(index_id) if index_id else None
    if got.get("error") or not reply or entry is None or getattr(LAST_FINISH, "reason", None) in ("length", "max_tokens"):
        return {}
    visual = _index_is_visual(entry, question)
    if visual and not image_jpeg:
        return {"lesson": "Not kept as a lesson: it is about a picture and there was none."}
    if _refers_back(question) if visual else LEAN.search(question) or len(training_sets.words(question)) < 2:
        return {"lesson": "Not kept as a lesson: the question only makes sense in this conversation. Good keeps it anyway."}
    rec = {"type": "api_answer", "source": "%s_answer" % got.get("source"), "model": got.get("model"), "prompt": question[:1000], "response": reply, "ideal_reply": reply[:1500]}
    if visual:
        rec["image_path"] = save_snapshot(index_id, image_jpeg, tag="api")      # encoded when it is trained on
        if not rec["image_path"]:
            return {}
    weight_index.record_example(index_id, rec)
    out = {"lesson": "Kept as a lesson for %s." % index_id}
    try:
        job = lora_trainer.maybe_auto_train(index_id)
        if job:
            out["train_job"] = job["job_id"]
    except Exception as e:
        print("[router] training after an API answer: %s" % e)
    return out


def _handle_chat(text, ask_grok_flag=False, index_override=None, detections=None,
                history=None, image_jpeg=None, vlm_mode=None, ask_claude_flag=False,
                grok_model=None, claude_model=None, model=None, ask_api_flag=False,
                provider=None):
    """Full loop. Returns a dict suitable for JSON."""
    is_vlm = VLM_MODE if vlm_mode is None else bool(vlm_mode)
    text = (text or "").strip()
    target = explicit_external_provider(text, ask_grok_flag, ask_claude_flag, ask_api_flag, provider)
    explicit_claude = target == "claude"
    explicit_grok = target == "grok"
    explicit_other = target is not None and target not in ("grok", "claude")
    explicit_cloud = target is not None
    if explicit_cloud:
        clean = strip_slash_command(text)
    else:
        clean = text
    if not clean:
        clean = "What do you see?" if explicit_cloud else ""
    if not clean:
        return {"reply": "", "overlays": [], "error": "empty message"}

    weight_index.ensure_index()
    with LLM_LOCK:
        if index_override:
            entry = weight_index.get_index(index_override)
            if entry is not None:
                uv = ("camera" in (entry.get("tools") or [])) or _has_word(clean, VISION_WORDS) or _has_word(clean, OVERLAY_WORDS)
                decision = {"index": entry["id"], "use_vision": uv, "method": "manual"}
            else:
                decision = keyword_route(clean) if explicit_cloud else route(clean)
        else:
            decision = keyword_route(clean) if explicit_cloud else route(clean)

        if decision.get("index") == "router":
            decision = dict(decision)
            decision["index"] = "general"
        manual = bool(index_override) and decision.get("method") == "manual"
        if not manual:
            decision = apply_auto_index(clean, decision)
        else:
            decision = dict(decision)
            decision["auto_created_index"] = False
            decision["auto_created_id"] = None
            decision["auto_created_description"] = None

        index_id = decision["index"]
        use_vision = bool(decision.get("use_vision"))
        weight_index.set_active_quiet(index_id)
        try:
            weight_index.record_index_use(index_id)
        except Exception:
            pass

        if explicit_claude:
            claude_vision = use_vision or bool(image_jpeg) or _has_word(clean, VISION_WORDS) or _has_word(clean, OVERLAY_WORDS)
            claude_used = None
            try:
                claude_used = resolve_call_model("claude", grok_model=grok_model, claude_model=claude_model, model=model)
                reply, overlays = ask_claude(clean, detections, claude_vision, history, image_jpeg=image_jpeg,
                                             model=claude_used)
                cloud_ctx = len(pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)) + 1
                source = "claude"
                error = None
            except Exception as e:
                reply = "Claude request failed: %s" % e
                overlays = []
                source = "claude"
                error = str(e)
                cloud_ctx = len(pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)) + 1
            if claude_used:
                weight_index.log_example(index_id, {
                    "type": "claude",
                    "model": claude_used,
                    "prompt": clean,
                    "response": reply,
                    "overlays": overlays,
                    "use_vision": claude_vision,
                    "detections": _detections_text(detections) if claude_vision else "",
                })
            return {
                "reply": reply,
                "overlays": overlays,
                "source": source,
                "model": claude_used,
                "index": index_id,
                "use_vision": claude_vision,
                "vlm_mode": is_vlm,
                "route_method": decision.get("method"),
                "context_messages": cloud_ctx,
                "history_messages_used": max(0, cloud_ctx - 1),
                "auto_created_index": bool(decision.get("auto_created_index")),
                "auto_created_id": decision.get("auto_created_id"),
                "auto_created_description": decision.get("auto_created_description"),
                "error": error,
            }

        if explicit_other:
            other_vision = use_vision or bool(image_jpeg) or _has_word(clean, VISION_WORDS) or _has_word(clean, OVERLAY_WORDS)
            other_used = None
            cloud_ctx = len(pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)) + 1
            try:
                other_used = resolve_call_model(target, model=model, with_image=bool(other_vision and image_jpeg))
                reply, overlays = ask_external(target, clean, detections, other_vision, history,
                                               image_jpeg=image_jpeg, model=other_used)
                error = None
            except Exception as e:
                reply = "%s request failed: %s" % (_provider_label(target), e)
                overlays = []
                error = str(e)
            if other_used:
                weight_index.log_example(index_id, {
                    "type": target,
                    "model": other_used,
                    "prompt": clean,
                    "response": reply,
                    "overlays": overlays,
                    "use_vision": other_vision,
                    "detections": _detections_text(detections) if other_vision else "",
                })
            return {
                "reply": reply,
                "overlays": overlays,
                "source": target,
                "provider": target,
                "model": other_used,
                "index": index_id,
                "use_vision": other_vision,
                "vlm_mode": is_vlm,
                "route_method": decision.get("method"),
                "context_messages": cloud_ctx,
                "history_messages_used": max(0, cloud_ctx - 1),
                "auto_created_index": bool(decision.get("auto_created_index")),
                "auto_created_id": decision.get("auto_created_id"),
                "auto_created_description": decision.get("auto_created_description"),
                "error": error,
            }

        if explicit_grok:
            grok_vision = use_vision or _has_word(clean, VISION_WORDS) or _has_word(clean, OVERLAY_WORDS)
            grok_used = None
            try:
                grok_img = bool(grok_vision and image_jpeg)
                grok_used = resolve_call_model("grok", grok_model=grok_model, claude_model=claude_model, model=model,
                                               with_image=grok_img)
                reply, overlays = ask_grok(clean, detections, grok_vision, history, image_jpeg=image_jpeg,
                                           model=grok_used)
                cloud_ctx = len(pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)) + 1
                source = "grok"
                error = None
            except Exception as e:
                reply = "Grok request failed: %s" % e
                overlays = []
                source = "grok"
                error = str(e)
                cloud_ctx = len(pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)) + 1
            if grok_used:
                weight_index.log_example(index_id, {
                    "type": "grok",
                    "model": grok_used,
                    "prompt": clean,
                    "response": reply,
                    "overlays": overlays,
                    "use_vision": grok_vision,
                    "detections": _detections_text(detections) if grok_vision else "",
                })
            return {
                "reply": reply,
                "overlays": overlays,
                "source": source,
                "model": grok_used,
                "index": index_id,
                "use_vision": grok_vision,
                "vlm_mode": is_vlm,
                "route_method": decision.get("method"),
                "context_messages": cloud_ctx,
                "history_messages_used": max(0, cloud_ctx - 1),
                "auto_created_index": bool(decision.get("auto_created_index")),
                "auto_created_id": decision.get("auto_created_id"),
                "auto_created_description": decision.get("auto_created_description"),
                "error": error,
            }

        try:
            reply, swap, overlays = execute(
                clean, index_id, use_vision, detections, history,
                image_jpeg=image_jpeg, vlm_mode=is_vlm,
            )
            error = None
        except Exception as e:
            reply = "Local model error: %s" % e
            swap = {"detail": "not run"}
            overlays = []
            error = str(e)
        weight_index.log_example(index_id, {
            "type": "interaction",
            "prompt": clean,
            "response": reply,
            "overlays": overlays,
            "use_vision": use_vision,
            "detections": _detections_text(detections) if use_vision else "",
        })
        return {
            "reply": reply,
            "overlays": overlays,
            "source": "local",
            "index": index_id,
            "use_vision": use_vision,
            "vlm_mode": is_vlm,
            "route_method": decision.get("method"),
            "context_messages": swap.get("context_messages", 1),
            "history_messages_used": swap.get("history_messages_used", 0),
            "context_size": swap.get("context_size"),
            "context_overflow_retries": swap.get("context_overflow_retries", 0),
                "auto_created_index": bool(decision.get("auto_created_index")),
                "auto_created_id": decision.get("auto_created_id"),
                "auto_created_description": decision.get("auto_created_description"),
            "weights": swap.get("detail"),
            "lora_applied": swap.get("lora_applied", False),
            "clear_overlay": bool(swap.get("clear_overlay", False)),
            "raw_reply": swap.get("raw_reply", ""),
            "error": error,
        }


# ---------------------------------------------------------------- unified external providers
# One dispatch path for every external API provider (grok, claude, openai, gemini,
# openrouter, base44). External APIs are only called for an explicit Ask button,
# slash command (/api, /grok, /claude, /openai, /gemini, /openrouter, /base44),
# Fix output, or Fix model.

SLASH_COMMANDS = ["/openrouter", "/openai", "/gemini", "/base44", "/claude", "/grok", "/api"]


def _slash_match(text, cmd):
    t = (text or "").strip().lower()
    if not t.startswith(cmd):
        return False
    rest = t[len(cmd):]
    return rest == "" or rest[0] in " \t:,-"


def slash_provider(text):
    """Provider named by a leading slash command, 'active' for /api, else None."""
    for cmd in SLASH_COMMANDS:
        if _slash_match(text, cmd):
            name = cmd[1:]
            return "active" if name == "api" else name
    return None


def strip_slash_command(text):
    t = (text or "").strip()
    for cmd in SLASH_COMMANDS:
        if _slash_match(t, cmd):
            return t[len(cmd):].lstrip(" :,-")
    return t


def explicit_external_provider(text, ask_grok_flag=False, ask_claude_flag=False,
                               ask_api_flag=False, provider=None):
    """Which external provider an explicit request targets, or None for the local model."""
    sp = slash_provider(text)
    if sp == "active":
        return get_active_selection()[0]
    if sp:
        return sp
    if ask_claude_flag:
        return "claude"
    if ask_grok_flag:
        return "grok"
    if provider:
        p = normalize_provider(provider)
        if p:
            return p
    if ask_api_flag:
        return get_active_selection()[0]
    return None


def _openai_style_text(result, label):
    try:
        choice = result["choices"][0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
        finish = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise RuntimeError("unexpected %s reply: %s" % (label, str(result)[:200]))
    content = (content or "").strip()
    if not content:
        raise RuntimeError("%s returned empty content (finish_reason=%s)" % (label, finish))
    return content, finish


def _base44_text(result):
    """InvokeLLM returns a string, or an object when response_json_schema is used."""
    val = result
    if isinstance(result, dict):
        for k in ("response", "output", "result", "text", "content", "data"):
            if k in result and result[k] not in (None, ""):
                val = result[k]
                break
    if isinstance(val, (dict, list)):
        return json.dumps(val)
    return str(val or "").strip()


def _post_json_text(url, payload, headers=None, timeout=120):
    """The same, but the answer may be plain text."""
    row = api_use.sending(url, json.dumps(payload), _api_name(url), LLAMA_URL)
    try:
        got = _post_text(url, payload, headers, timeout)
    except BaseException:
        api_use.ended(row, False)
        raise
    api_use.ended(row, True)
    return got


def _post_text(url, payload, headers=None, timeout=120):
    """POST JSON, return parsed JSON or the raw string body."""
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise RuntimeError("HTTP %s from %s %s" % (e.code, url, detail))
    try:
        return json.loads(body)
    except ValueError:
        return body


def call_external_provider(provider, prompt, system=None, image_jpeg=None, history=None, model=None,
                           max_tokens=900, json_mode=False, temperature=0.2, use_vision=False,
                           detections=None, timeout=None):
    """Unified explicit call to any supported external provider. Returns raw reply text.

    prompt may be a plain string. history is a list of {"role", "content"} chat turns.
    """
    LAST_FINISH.reason = None
    pictures = list(image_jpeg) if isinstance(image_jpeg, (list, tuple)) else [image_jpeg] if image_jpeg else []     # several go in one request
    provider = normalize_provider(provider)
    if not provider:
        raise RuntimeError("unknown API provider")
    info = PROVIDERS[provider]
    label = info["label"]
    key = get_provider_key(provider)
    if not key:
        raise RuntimeError(_missing_key_error(provider))
    if not model:
        model = resolve_call_model(provider, with_image=bool(image_jpeg))
    system = system or "You are helping a small robot running on a Jetson TX1. Answer briefly and practically."
    hist = pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET) if history else []
    user_text = prompt

    if info["api"] == "anthropic":
        messages = []
        for h in hist:
            role = h["role"]
            content_str = h["content"]
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] = messages[-1]["content"] + "\n" + content_str
            else:
                messages.append({"role": role, "content": content_str})
        if messages and messages[0]["role"] != "user":
            messages = messages[1:]
        if image_jpeg:
            content = [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.b64encode(j).decode("ascii")}} for j in pictures]
            content.append({"type": "text", "text": user_text})
        else:
            content = user_text
        if messages and messages[-1]["role"] == "user":
            messages.append({"role": "assistant", "content": "Understood."})
        messages.append({"role": "user", "content": content})
        data = {"model": model, "max_tokens": max_tokens, "system": system, "messages": messages}
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        result = _post_json(info["url"], data, headers=headers, timeout=timeout or 240)
        parts = []
        for b in (result.get("content") or []) if isinstance(result, dict) else []:
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text"):
                parts.append(b["text"])
        raw = "\n".join(parts).strip()
        if isinstance(result, dict):
            LAST_FINISH.reason = result.get("stop_reason")
        if not raw:
            raise RuntimeError("unexpected Claude reply: %s" % str(result)[:200])
        return raw

    if info["api"] == "base44":
        url = base44_endpoint()
        lines = [system, ""]
        for h in hist:
            lines.append("%s: %s" % ("User" if h["role"] == "user" else "Assistant", h["content"]))
        lines.append("User: %s" % user_text)
        if hist:
            lines.append("Assistant:")
        data = {"prompt": "\n".join(lines)}
        if model and model != "automatic":
            data["model"] = model
        if json_mode:
            data["response_json_schema"] = {
                "type": "object",
                "properties": {
                    "training_examples": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"prompt": {"type": "string"}, "ideal_reply": {"type": "string"}},
                        },
                    },
                },
            }
        if image_jpeg:
            data["file_urls"] = [_image_data_uri(j) for j in pictures]
        headers = {"Authorization": "Bearer " + key}
        cfg = load_base44_config()
        if cfg.get("app_id"):
            headers["X-App-Id"] = cfg["app_id"]
        result = _post_json_text(url, data, headers=headers, timeout=timeout or 240)
        raw = _base44_text(result)
        if not raw:
            raise RuntimeError("Base44 returned an empty reply")
        return raw

    # OpenAI-compatible chat completions: grok, openai, gemini, openrouter.
    messages = [{"role": "system", "content": system}]
    messages.extend(hist)
    if image_jpeg:
        content = [{"type": "image_url", "image_url": {"url": _image_data_uri(j)}} for j in pictures]
        content.append({"type": "text", "text": user_text})
    else:
        content = user_text
    messages.append({"role": "user", "content": content})
    data = {"model": model, "messages": messages}
    if provider == "openai":
        # GPT-5 family only accepts the default temperature.
        if not str(model).startswith("gpt-5"):
            data["temperature"] = temperature
        data["max_completion_tokens"] = max_tokens
    else:
        data["temperature"] = temperature
        if provider != "grok":
            data["max_tokens"] = max_tokens
    if json_mode:
        data["response_format"] = {"type": "json_object"}
    headers = {"Authorization": "Bearer " + key}
    if provider == "openrouter":
        headers["X-Title"] = "TX1 Local Agent"
    result = _post_json(info["url"], data, headers=headers, timeout=timeout or 240)
    content, finish = _openai_style_text(result, label)
    LAST_FINISH.reason = finish
    return content


def ask_external(provider, text, detections=None, use_vision=False, history=None, image_jpeg=None, model=None):
    """Explicit Ask for providers other than Grok / Claude. Returns (reply, overlays)."""
    system = "You are helping a small robot running on a Jetson TX1. Answer briefly and practically."
    attach = bool(image_jpeg) and (use_vision or bool(image_jpeg))
    if use_vision or attach:
        system = system + "\n" + OVERLAY_INSTRUCTIONS
    user_text = text
    det_list = (detections or {}).get("detections") if isinstance(detections, dict) else detections
    if det_list or (use_vision and not attach):
        user_text += "\n[" + _detections_text(detections) + "]"
    raw = call_external_provider(provider, user_text, system=system, image_jpeg=image_jpeg if attach else None,
                                 history=history, model=model, max_tokens=512, temperature=0.3)
    return parse_overlays(raw)


# ---------------------------------------------------------------- supervised fixes
# Grok / Claude are called here ONLY from an explicit fix button click
# (POST /api/fix). Rating a reply "Bad" never calls them.


def _get_xai_key():
    key = get_provider_key("grok")
    if key:
        return key
    raise RuntimeError(_missing_key_error("grok"))


def provider_key_available(provider):
    try:
        return bool(get_provider_key(provider))
    except Exception:
        return False


LAST_FINISH = threading.local()


def call_provider(provider, system, user_text, image_jpeg=None, max_tokens=900, model=None, json_mode=False):
    """Single explicit call to any external API provider (Grok, Claude, OpenAI, Gemini,
    OpenRouter, Base44). Returns the raw text reply.

    Grok reasoning models spend part of their budget thinking, so Grok is not
    capped with max_tokens (same as ask_grok). json_mode asks for a JSON object.
    """
    provider = normalize_provider(provider) or (provider or "").strip().lower()
    if provider not in PROVIDERS:
        raise RuntimeError("provider must be one of: %s" % ", ".join(PROVIDER_ORDER))
    timeout = 120 if provider == "grok" else 240
    return call_external_provider(provider, user_text, system=system, image_jpeg=image_jpeg,
                                  model=model, max_tokens=max_tokens, json_mode=json_mode,
                                  temperature=0.2, timeout=timeout)


def _extract_json_object(text):
    """Find the first JSON object in a model reply (tolerates code fences / prose)."""
    if not text:
        return None
    decoder = json.JSONDecoder()
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    pos = cleaned.find("{")
    while pos >= 0:
        try:
            obj, _end = decoder.raw_decode(cleaned, pos)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        pos = cleaned.find("{", pos + 1)
    return None


def _index_is_visual(entry, prompt):
    tools = entry.get("tools") or []
    iid = entry.get("id") or ""
    return ("camera" in tools) or iid.startswith("vision") or bool(entry.get("overlay_hint")) \
        or _has_word(prompt, VISION_WORDS) or _has_word(prompt, OVERLAY_WORDS)


def _provider_label(provider):
    p = normalize_provider(provider)
    if p:
        return PROVIDERS[p]["label"]
    return "Grok" if provider == "grok" else "Claude"


def _resolve_index(index_id):
    entry = weight_index.get_index(index_id) if index_id else None
    if entry is None:
        entry = weight_index.get_active() or {}
    return entry, (entry.get("id") or "general")


def _call_fix_provider(provider, system, user_text, image_jpeg, max_tokens, model, json_mode=False):
    try:
        return call_provider(provider, system, user_text, image_jpeg=image_jpeg, max_tokens=max_tokens,
                             model=model, json_mode=json_mode)
    except TypeError:
        # Test doubles may not accept json_mode.
        return call_provider(provider, system, user_text, image_jpeg=image_jpeg, max_tokens=max_tokens,
                             model=model)


def save_snapshot(index_id, image_jpeg, tag):
    """Save a camera picture for training. Returns its path, or "" if that failed."""
    if not image_jpeg or not isinstance(image_jpeg, (bytes, bytearray)):
        return ""
    try:
        root = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT", weight_index.INDEX_ROOT))
        img_dir = os.path.join(root, "fix_images")
        if not os.path.isdir(img_dir):
            os.makedirs(img_dir)
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(index_id or "general")).strip("_") or "general"
        img_path = os.path.join(img_dir, "%s_%s_%d.jpg" % (slug, tag, int(time.time() * 1000)))
        with open(img_path, "wb") as f:
            f.write(bytes(image_jpeg))
        return img_path
    except (IOError, OSError):
        return ""


def _save_and_embed_snapshot(index_id, image_jpeg, tag="fix"):
    """Save a camera JPEG snapshot for Fix output / Fix model and encode its visual embedding.

    Returns (image_path, emb_path). Never raises; falls back gracefully when
    tx1-img-embed or mmproj is unavailable.
    """
    img_path = save_snapshot(index_id, image_jpeg, tag)
    if not img_path:
        return "", ""
    emb_path = ""
    try:
        if lora_trainer.img_embed_binary() and lora_trainer.mmproj_path():
            import web_trainer
            er = web_trainer.encode_image_embedding(img_path)
            if er.get("ok") and er.get("out"):
                emb_path = er["out"]
    except Exception:
        emb_path = ""
    return img_path, emb_path


def _saved_output(provider, prompt, bad_reply, index_id):
    """The correction this API gave for this very reply before, or None. One that was rated Bad does not count."""
    found = None
    for r in weight_index.load_examples(index_id):
        same = (r.get("prompt") or "").strip() == (prompt or "").strip()
        if same and r.get("type") == "teacher_correction" and r.get("provider") == provider and (r.get("bad_reply") or "").strip() == (bad_reply or "").strip():
            found = r
        elif same and found and r.get("type") == "bad" and (r.get("response") or "").strip() == (found.get("corrected_reply") or "").strip():
            found = None
    return found


def known_answer(prompt, bad_reply, index_id):
    """What he should have said instead of this, if a person or an API has told it already, or "". The newest counts, a person's before any other."""
    same = lambda r: (r.get("prompt") or "").strip() == (prompt or "").strip()
    said = lambda r: (r.get("bad_reply") or r.get("response") or "").strip() == (bad_reply or "").strip()
    mine, theirs = "", ""
    for r in weight_index.load_examples(index_id):
        if not same(r):
            continue
        text = str(r.get("corrected_reply") or r.get("correction") or "").strip()
        if text and said(r) and r.get("type") == "teacher_correction":
            theirs = text
        elif text and said(r) and r.get("type") == "correction":
            mine = text
        elif r.get("type") == "bad" and theirs and (r.get("response") or "").strip() == theirs:
            theirs = ""                         # that one was no good either
    return mine or theirs


def fix_output(provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None, model=None):
    """Ask Grok/Claude for the corrected answer to a reply rated Bad.

    Logs a teacher correction with bad_reply + corrected_reply, then starts a
    background incremental LoRA training job when enough new examples have
    accumulated since the index's last LoRA train.
    """
    provider = (provider or "").strip().lower()
    entry, index_id = _resolve_index(index_id)
    visual = _index_is_visual(entry, prompt)
    saved = _saved_output(provider, prompt, bad_reply, index_id)
    if saved:
        return {"ok": True, "mode": "output", "provider": saved.get("provider") or provider, "source": saved.get("source"), "model": saved.get("model"), "index": index_id,
                "reply": saved["corrected_reply"], "overlays": saved.get("overlays") or [], "saved": True, "reused": True,
                "usable_examples": lora_trainer.usable_example_count(index_id), "auto_train_every": lora_trainer.auto_train_every()}
    batch = _reusable_fix(provider, prompt, bad_reply, index_id)        # a training set for this answer holds the right one, too
    if batch and right_answer(batch, prompt):
        return {"ok": True, "mode": "output", "provider": provider, "source": batch["source"], "model": batch.get("model"), "index": index_id,
                "reply": right_answer(batch, prompt), "overlays": [], "saved": True, "reused": True,
                "usable_examples": lora_trainer.usable_example_count(index_id), "auto_train_every": lora_trainer.auto_train_every()}
    system = (
        "You are a teacher correcting a small local model running on a Jetson TX1 robot. "
        "The local model's answer was rated bad by the user. Write the corrected answer "
        "the local model should have given: accurate, brief (one to three sentences), and "
        "directly answering the user. Reply with only the corrected answer."
    )
    if visual and image_jpeg:
        system = system + "\n" + OVERLAY_INSTRUCTIONS
    lines = [
        "Task index: %s" % index_id,
        "Index description: %s" % (entry.get("description") or ""),
        "Index system prompt: %s" % (entry.get("system_prompt") or ""),
    ]
    if entry.get("overlay_hint"):
        lines.append("Overlay hint: %s" % entry.get("overlay_hint"))
    lines.append("")
    lines.append("User prompt: %s" % prompt)
    if detections is not None and visual:
        lines.append(_detections_text(detections))
    lines.append("")
    lines.append("Bad local reply: %s" % (bad_reply or "(empty)"))
    if image_jpeg:
        lines.append("")
        lines.append("The attached image is the live camera snapshot at the time of the request.")
    try:
        used_model = model or resolve_call_model(provider, with_image=bool(image_jpeg))
        raw = _call_fix_provider(provider, system, "\n".join(lines), image_jpeg, 700, used_model)
    except Exception as e:
        return {"ok": False, "mode": "output", "provider": provider, "index": index_id,
                "error": "%s fix failed: %s" % (_provider_label(provider), e)}
    corrected, overlays = parse_overlays(raw)
    if not corrected:
        return {"ok": False, "mode": "output", "provider": provider, "index": index_id,
                "error": "%s returned an empty correction." % _provider_label(provider)}
    source = "%s_fix_output" % provider
    snap_path, snap_emb = ("", "")
    if image_jpeg:
        snap_path, snap_emb = _save_and_embed_snapshot(index_id, image_jpeg, tag="fix_output")
    rec = {
        "type": "teacher_correction",
        "source": source,
        "provider": provider,
        "model": used_model,
        "prompt": prompt,
        "response": bad_reply,
        "bad_reply": bad_reply,
        "corrected_reply": corrected,
        "correction": corrected,
        "overlays": overlays,
        "had_image": bool(image_jpeg),
    }
    if snap_path:
        rec["image_path"] = snap_path
    if snap_emb:
        rec["image_emb"] = snap_emb
    path = weight_index.record_example(index_id, rec)
    job = None
    auto_err = None
    try:
        job = lora_trainer.maybe_auto_train(index_id)
    except Exception as e:
        auto_err = str(e)
    out = {
        "ok": True,
        "mode": "output",
        "provider": provider,
        "source": source,
        "model": used_model,
        "index": index_id,
        "reply": corrected,
        "overlays": overlays,
        "saved": True,
        "path": path,
        "usable_examples": lora_trainer.usable_example_count(index_id),
        "auto_train_every": lora_trainer.auto_train_every(),
    }
    if job:
        out["train_job"] = job["job_id"]
        out["training"] = "Background LoRA training started on the TX1 for index %s." % index_id
    elif auto_err:
        out["training"] = "Could not start background training: %s" % auto_err
    return out


def _parse_training_batch(patch):
    raw = patch.get("training_examples") or patch.get("examples") or []
    if isinstance(raw, dict):
        raw = [raw]
    pairs = []
    if not isinstance(raw, list):
        return pairs
    for item in raw:
        if not isinstance(item, dict):
            continue
        p = item.get("prompt") or item.get("input") or item.get("user")
        a = item.get("ideal_reply") or item.get("reply") or item.get("output") or item.get("assistant")
        if isinstance(p, str) and isinstance(a, str) and p.strip() and a.strip():
            pairs.append({"prompt": p.strip()[:1000], "reply": a.strip()[:1500]})
    return pairs


def saved_fix(prompt, bad_reply, index_id):
    """What an API answered to Fix model about this reply before, from the disk, or None. Never asks again for what is there."""
    ask = ((prompt or "").strip(), (bad_reply or "").strip())
    said = lambda r, k: ((r.get(k) or "").strip(), (r.get("bad_reply") or "").strip())
    rows = weight_index.load_examples(index_id)
    rows = [r for r in rows if r.get("type") == "fix_model_example" and str(r.get("source")).endswith("_fix_model_batch") and said(r, "failed_prompt") == ask
            or r.get("type") == "model_fix" and said(r, "prompt") == ask]
    pairs, about = [], {}
    for r in rows:
        if r["type"] == "model_fix":
            about = r
            continue
        p = {"prompt": r["prompt"], "reply": r["ideal_reply"], "kind": r["type"], "source": r.get("source")}
        for k in ("image_path", "image_emb"):
            if r.get(k) and os.path.isfile(r[k]):
                p[k] = r[k]
        pairs.append(p)
    if not pairs:
        return None
    return {"ok": True, "index": index_id, "pairs": pairs, "provider": rows[-1].get("provider"), "model": rows[-1].get("model"),
            "source": pairs[-1]["source"], "diagnosis": about.get("diagnosis") or "", "lora": about.get("lora"), "again": True}


def _reusable_fix(provider, prompt, bad_reply, index_id):
    """The answer this API gave before, unless he has practised it all and still gives the bad reply: then a new one is worth asking for."""
    import practice
    saved = saved_fix(prompt, bad_reply, index_id)
    return saved if saved and saved["provider"] == provider and not all(practice.finished(index_id, p) for p in saved["pairs"]) else None


def fix_model(provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None, model=None,
             job=None, rerun=True):
    """Get a corrective training batch, from the disk or from the API, then really train the index LoRA.

    The trainer starts from the index's current LoRA weights when they exist.
    After training, the new adapter is loaded and the failed prompt is re-run
    on the updated local weights.
    """
    if job:
        lora_trainer.update_job(job, state="running")
    index_id = _resolve_index(index_id)[1]
    got = _reusable_fix(provider, prompt, bad_reply, index_id) or ask_fix(provider, prompt, bad_reply, index_id, image_jpeg, detections, model)
    return train_fix(got, prompt, bad_reply, image_jpeg, detections, job, rerun)


def ask_fix(provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None, model=None):
    """Ask the API for training examples and save them at once. Trains nothing."""
    provider = (provider or "").strip().lower()
    entry, index_id = _resolve_index(index_id)
    label = _provider_label(provider)
    if not lora_trainer.trainer_binary():
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id,
                "error": "LoRA trainer is not installed, so weights cannot be updated. Run: bash jetson-native/setup_lora_trainer.sh"}
    config = {
        "id": index_id,
        "description": entry.get("description") or "",
        "system_prompt": entry.get("system_prompt") or "",
        "keywords": list(entry.get("keywords") or []),
        "overlay_hint": entry.get("overlay_hint") or "",
        "has_lora": bool(lora_trainer.current_lora(index_id)),
    }
    system = (
        "You are training a small local vision-language model (SmolVLM-500M) that runs on a Jetson TX1 robot. "
        "The user rated its answer bad. Your job is to produce training data that will be used to update this "
        "task index's LoRA weights on the device. Reply with ONLY a JSON object:\n"
        '{"diagnosis": "1-2 sentences on why the small model failed", '
        '"training_examples": [{"prompt": "user request", "ideal_reply": "the answer the local model should give"}], '
        '"lora": {"rank": 8, "alpha": 8, "lr": 0.0003, "steps": 12}}\n'
        "Give 6 to 10 diverse training examples anchored on the failed prompt: include the failed prompt itself "
        "with the ideal reply, close paraphrases, and nearby requests of the same kind. Keep ideal replies short, "
        "in the style the index system prompt asks for. If the index uses OVERLAY lines, keep that format in the "
        "ideal replies. Do not change the system prompt; the weights are what get updated."
    )
    lines = [
        "Current index config:",
        json.dumps(config, indent=2),
        "",
        "User prompt: %s" % prompt,
    ]
    if detections is not None and _index_is_visual(entry, prompt):
        lines.append(_detections_text(detections))
    lines.append("Bad local reply: %s" % (bad_reply or "(empty)"))
    known = known_answer(prompt, bad_reply, index_id)
    if known:
        lines.append("Correct reply, already checked: %s" % known)
        lines.append("Use that reply as it is for the failed prompt, and build the other examples on what it says. Don't work it out again.")
    snap_path = save_snapshot(index_id, image_jpeg, tag="fix_model") if image_jpeg else ""      # encoded when it is trained on
    if image_jpeg:
        lines.append("The attached image is what the camera showed at the time of the request. Every example is trained together with it, "
                     "so each ideal reply must be true for this very picture.")
    try:
        used_model = model or resolve_call_model(provider, with_image=bool(image_jpeg))
        raw = _call_fix_provider(provider, system, "\n".join(lines), image_jpeg, 4096, used_model, json_mode=True)
    except Exception as e:
        err = "%s fix failed: %s" % (label, e)
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id, "error": err}
    patch = _extract_json_object(raw)
    if patch is None:
        finish_reason = getattr(LAST_FINISH, "reason", None)
        err = "%s did not return a JSON training batch. Nothing was changed." % label
        if finish_reason:
            err += " finish_reason=%s." % finish_reason
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id,
                "error": err, "raw": (raw or "")[:300]}
    pairs = _parse_training_batch(patch)
    diagnosis = str(patch.get("diagnosis") or "").strip()
    if not pairs:
        err = "%s returned no usable training examples. Weights were not changed." % label
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id,
                "error": err, "raw": (raw or "")[:300]}
    if known:                                   # what is known to be right stays right, whatever came back
        ask = prompt.strip().lower()
        pairs = [{"prompt": prompt.strip()[:1000], "reply": known[:1500]}] + [p for p in pairs if p["prompt"].strip().lower() != ask]

    source = "%s_fix_model_batch" % provider
    hp = patch.get("lora") if isinstance(patch.get("lora"), dict) else patch.get("hyperparameters")
    for p in pairs:
        p.update({"kind": "fix_model_example", "source": source}, **({"image_path": snap_path} if snap_path else {}))
        rec = {
            "type": "fix_model_example",
            "source": source,
            "provider": provider,
            "model": used_model,
            "prompt": p["prompt"],
            "ideal_reply": p["reply"],
            "failed_prompt": prompt,
            "bad_reply": bad_reply,
        }
        if snap_path:
            rec["image_path"] = snap_path
        weight_index.record_example(index_id, rec)
    weight_index.record_example(index_id, {
        "type": "model_fix",
        "source": "%s_fix_model" % provider,
        "provider": provider,
        "model": used_model,
        "prompt": prompt,
        "bad_reply": bad_reply,
        "diagnosis": diagnosis,
        "batch_size": len(pairs),
        "had_image": bool(image_jpeg),
        "lora": hp if isinstance(hp, dict) else None,
    })
    return {"ok": True, "index": index_id, "pairs": pairs, "provider": provider, "model": used_model, "source": source, "diagnosis": diagnosis, "lora": hp}


def train_fix(got, prompt, bad_reply, image_jpeg=None, detections=None, job=None, rerun=True):
    """Train on what ask_fix() or saved_fix() returned, and try the question again."""
    if not got.get("ok"):
        if job:
            lora_trainer.update_job(job, state="error", error=got.get("error"), message=got.get("error"))
        return got
    index_id, pairs, provider, source, used_model, diagnosis = [got.get(k) for k in ("index", "pairs", "provider", "source", "model", "diagnosis")]
    entry, label = weight_index.get_index(index_id) or {}, _provider_label(provider)
    if image_jpeg is None and pairs[0].get("image_path"):
        try:
            with open(pairs[0]["image_path"], "rb") as f:
                image_jpeg = f.read()
        except (OSError, IOError):
            pass

    train_pairs = lora_trainer.training_pairs(index_id)
    have = set((p["prompt"], p["reply"]) for p in train_pairs)
    for p in pairs:
        if (p["prompt"], p["reply"]) not in have:
            train_pairs.append(p)
    # Newest fix examples first + small replay, trained for 2 full passes.
    lora_trainer.set_fix_batch_hint(focus_pairs=pairs, new_count=len(pairs))
    train = lora_trainer.run_training(index_id, pairs=train_pairs, hparams=got.get("lora"), job=job,
                                      reason="%s fix model" % label)
    if not train.get("ok"):
        err = train.get("error") or "training failed"
        if job:
            lora_trainer.update_job(job, state="error", error=err, message="Training failed: %s" % err)
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id,
                "error": err, "diagnosis": diagnosis, "batch_size": len(pairs)}

    new_reply = None
    new_overlays = []
    rerun_error = None
    if rerun:
        if job:
            lora_trainer.update_job(job, message="Re-running the original prompt on the updated local weights...")
        try:
            weight_index.apply_index_weights(index_id)
            new_reply, _swap, new_overlays = execute(
                prompt, index_id, bool(image_jpeg) or _index_is_visual(entry, prompt),
                detections=detections, image_jpeg=image_jpeg)
        except Exception as e:
            rerun_error = str(e)

    summary = ["Model fix by %s for index '%s': LoRA weights trained on the TX1." % (label, index_id)]
    if got.get("again"):
        summary.append("Used the answer %s gave before, from the SSD. Nothing was sent." % label)
    if diagnosis:
        summary.append("Diagnosis: " + diagnosis)
    summary.append("Training batch: %d examples from %s, %s samples trained." % (
        len(pairs), label, train.get("samples")))
    summary.append("Started from: %s" % train.get("started_from"))
    summary.append("LoRA: rank %s, alpha %s, lr %s, %s steps. Loss %s -> %s." % (
        train.get("rank"), train.get("alpha"), train.get("lr"), train.get("steps"),
        lora_trainer._fmt(train.get("loss_start")), lora_trainer._fmt(train.get("loss_end"))))
    summary.append("Adapter: %s" % train.get("lora_path"))
    if train.get("backup"):
        summary.append("Previous adapter backed up to %s" % train.get("backup"))
    if train.get("warning"):
        summary.append("Note: %s" % train.get("warning"))
    if new_reply is not None:
        summary.append("New reply from the updated local weights: " + new_reply)
    elif rerun_error:
        summary.append("Could not re-run the prompt: " + rerun_error)
    result = {
        "ok": True,
        "mode": "model",
        "provider": provider,
        "source": source,
        "model": used_model,
        "index": index_id,
        "diagnosis": diagnosis,
        "batch_size": len(pairs),
        "training": train,
        "reply": new_reply,
        "overlays": new_overlays,
        "summary": "\n".join(summary),
        "weights_updated": True,
        "saved": True,
    }
    if job:
        lora_trainer.update_job(job, state="done", finished=lora_trainer._now(), result=result,
                               message="Done. New reply from the updated weights is ready.")
    return result


def right_answer(got, prompt):
    """What he should have said to this, out of the lessons of ask_fix() or saved_fix(), or ""."""
    ask = (prompt or "").strip().lower()
    return next((p["reply"] for p in got.get("pairs") or [] if p["prompt"].strip().lower() == ask), "")


def start_fix_model_job(provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None, model=None):
    """Queue a manual Fix model job on the high-priority queue. Never rejects it.

    If a background web_learn job is running it is paused (and resumed later);
    a running auto_incremental job is canceled. If another fix_model is running,
    this one waits its turn in FIFO order.
    """
    entry, index_id = _resolve_index(index_id)
    if lora_trainer.shutdown_requested():
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id,
                "error": "agent is shutting down"}

    got, ready = {}, threading.Event()
    got.update(_reusable_fix(provider, prompt, bad_reply, index_id) or {})

    def ask(job):
        # At once, not when the training's turn comes: the answer is on the disk before anything can interrupt it.
        try:
            with api_use.asked("Fix model"):
                got.update(ask_fix(provider, prompt, bad_reply, index_id, image_jpeg, detections, model))
        except Exception as e:
            got.update(ok=False, error="Fix model failed: %s" % e)
        lora_trainer.update_job(job, right=right_answer(got, prompt))
        if job.get("state") == "queued":
            lora_trainer.update_job(job, message="%s answered: %d lessons saved. They train after the current training." % (_provider_label(provider), len(got["pairs"]))
                                    if got.get("ok") else str(got.get("error")))
        ready.set()

    def worker(job):
        try:
            if not ready.is_set():
                lora_trainer.update_job(job, message="Waiting for the answer of %s..." % _provider_label(provider))
            while not ready.wait(0.2):
                if lora_trainer.stop_requested(job):
                    return
            res = train_fix(got, prompt, bad_reply, image_jpeg, detections, job)
            if not res.get("ok") and not lora_trainer.stop_requested(job):
                lora_trainer.update_job(job, state="error", error=res.get("error"),
                                       message=res.get("error") or "Fix model failed", result=res,
                                       finished=lora_trainer._now())
        except Exception as e:
            lora_trainer.update_job(job, state="error", error=str(e), message="Fix model failed: %s" % e,
                                   finished=lora_trainer._now())

    before, _ = lora_trainer.scheduler_snapshot()
    job, queued, pos = lora_trainer.submit_job(index_id, "fix_model", worker)
    job["provider"] = provider
    if got.get("ok"):
        lora_trainer.update_job(job, right=right_answer(got, prompt))
        ready.set()
    else:
        t = threading.Thread(target=ask, args=(job,), name="fix-model-ask")
        t.daemon = True
        t.start()
    # Keep the fix request so a job interrupted before its examples were
    # generated can be rebuilt after a restart.
    try:
        with lora_trainer.TRAIN_LOCK:
            job["prompt"] = prompt
            job["bad_reply"] = bad_reply
            if model:
                job["model"] = model
            if not job.get("source"):
                job["source"] = "fix_model"
        lora_trainer.save_queue()
    except Exception:
        pass
    out = {"ok": True, "async": True, "job_id": job["job_id"], "job": job["job_id"],
           "mode": "model", "provider": provider, "index": index_id,
           "queued": bool(queued), "queue_position": pos,
           "reused": bool(got.get("again")),
           "message": "Training on the answer from before. Nothing is sent." if got.get("again") else "Asking %s for lessons..." % _provider_label(provider)}
    if queued:
        out["message"] = "Queued (#%d) — will run after current training finishes" % max(1, pos)
    if before and before.get("kind") == "web_learn":
        out["paused_jobs"] = [{"job_id": before.get("job_id"), "kind": "web_learn", "index": before.get("index")}]
    return out


def supervised_fix(mode, provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None,
                  model=None):
    mode = (mode or "").strip().lower()
    provider = normalize_provider(provider) or (provider or "").strip().lower()
    if provider not in PROVIDERS:
        return {"ok": False, "error": "provider must be one of: %s" % ", ".join(PROVIDER_ORDER)}
    if model not in (None, ""):
        if not valid_model_id(model):
            return {"ok": False, "mode": mode, "provider": provider,
                    "error": "invalid %s model id" % provider}
        model = model.strip()
    else:
        model = None
    if mode == "output":
        with api_use.asked("Fix output"):
            return fix_output(provider, prompt, bad_reply, index_id, image_jpeg, detections, model=model)
    if mode == "model":
        with api_use.asked("Fix model"):
            return fix_model(provider, prompt, bad_reply, index_id, image_jpeg, detections, model=model)
    return {"ok": False, "error": "mode must be output or model"}


if __name__ == "__main__":
    msg = " ".join(sys.argv[1:]) or "Hello"
    print(json.dumps(handle_chat(msg), indent=2))


# ------------------------------------------------------------------ router ("indexer") training data

ROUTER_FEWSHOT_USER = "what do you see right now?"
ROUTER_FEWSHOT_REPLY = '{"index": "vision_scene", "use_vision": true}'
_ROUTER_LOG_LOCK = threading.RLock()


def router_system_prompt(catalog=None):
    """The exact system prompt route() sends (catalog changes as indices are added).

    catalog: lines to list instead of the whole catalog, for training."""
    return (
        "You are a router. Choose which skill index should answer the user.\n"
        "Skill indices:\n" + (_catalog_text() if catalog is None else catalog) + "\n"
        'Reply with only JSON: {"index": "<id>", "use_vision": true or false}. '
        "Set use_vision true if the user asks about what the camera sees or asks to highlight/point out something."
    )


def router_training_prefix(user_text, catalog=None):
    """Chat-template text llama-server builds for route()'s messages, up to 'Assistant:'."""
    return (
        "<|im_start|>" + router_system_prompt(catalog) + "\n\n"
        "User: " + ROUTER_FEWSHOT_USER + "<end_of_utterance>\n"
        "Assistant: " + ROUTER_FEWSHOT_REPLY + "<end_of_utterance>\n"
        "User: " + (user_text or "").strip() + "<end_of_utterance>\n"
        "Assistant:"
    )


def normalize_route_text(text):
    t = (text or "").strip().lower()
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def router_train_every():
    try:
        return int(os.environ.get("AGENT_ROUTER_TRAIN_EVERY", 8))
    except (TypeError, ValueError):
        return 8


def _router_records():
    return weight_index.load_examples("router", excluded=True)


def _rewrite_router_records(records):
    weight_index.rewrite_examples("router", records)


def exclude_from_training(prompt, reply, since, excluded=True):
    """Mark everything recorded from one chat message, so that no training uses it. excluded=False
    undoes that. Weights that were already trained on it do not change. Returns the number of records."""
    norm = normalize_route_text(prompt)
    if not norm:
        return 0
    reply = (reply or "").strip()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(since - 1))

    def matches(r):
        kind = r.get("type")
        if kind == "router_example":
            return r.get("norm") == norm
        if kind == "web_learn_example":     # "learn about cats"
            topic = normalize_route_text(r.get("topic"))
            return bool(topic) and (" %s " % topic) in (" %s " % norm) and str(r.get("time") or "") >= stamp
        said = r.get("failed_prompt") if kind == "fix_model_example" else r.get("prompt")
        return normalize_route_text(said) == norm and \
            reply in ((r.get("response") or "").strip(), (r.get("bad_reply") or "").strip())

    n = 0
    with _ROUTER_LOG_LOCK, weight_index._LOCK:
        for path in glob.glob(os.path.join(weight_index.DATASETS_DIR, "*.jsonl")):
            index_id = os.path.basename(path)[:-len(".jsonl")]
            if index_id == "driving":
                continue
            records = weight_index.load_examples(index_id, excluded=True)
            hits = [r for r in records if isinstance(r, dict) and bool(r.get("excluded")) != excluded and matches(r)]
            for r in hits:
                if excluded:
                    r["excluded"] = True
                else:
                    r.pop("excluded")
            if hits:
                weight_index.rewrite_examples(index_id, records)
                n += len(hits)
    return n


def record_routing_example(user_text, target_index, use_vision, source="person"):
    """Log one routing decision for the router LoRA.

    Deduplicated by normalized user text: a newer decision for the same text
    replaces the older one (corrections win). Returns dict info.
    """
    user_text = (user_text or "").strip()
    if not user_text or not target_index:
        return {"saved": False}
    weight_index.ensure_router_index()
    entry = weight_index.get_index(target_index)
    if entry is None or entry.get("id") in weight_index.UNROUTED:
        return {"saved": False, "reason": "invalid target"}
    target_index = entry.get("id")
    norm = normalize_route_text(user_text)
    if not norm:
        return {"saved": False}
    reply = json.dumps({"index": target_index, "use_vision": bool(use_vision)})
    correction = str(source or "").startswith("correction") or source in ("fix_model", "fix_output", "feedback")
    with _ROUTER_LOG_LOCK:
        records = _router_records()
        replaced = False
        for r in records:
            if r.get("type") == "router_example" and r.get("norm") == norm:
                was_excluded = r.pop("excluded", False)      # said again, and not excluded this time
                if r.get("corrected") and not correction and not was_excluded:
                    # Keep a user correction over a later automatic route.
                    return {"saved": False, "reason": "kept correction"}
                r["prompt"] = user_text
                r["ideal_reply"] = reply
                r["target_index"] = target_index
                r["use_vision"] = bool(use_vision)
                r["source"] = source
                r["corrected"] = bool(correction) or (bool(r.get("corrected")) and not was_excluded)
                r["updated"] = time.time()
                r["trained"] = False
                replaced = True
                break
        if not replaced:
            records.append({
                "type": "router_example",
                "prompt": user_text,
                "norm": norm,
                "ideal_reply": reply,
                "target_index": target_index,
                "use_vision": bool(use_vision),
                "source": source,
                "corrected": bool(correction),
                "trained": False,
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "updated": time.time(),
                "index": "router",
            })
        _rewrite_router_records(records)
    job = None
    try:
        job = maybe_train_router()
    except Exception:
        job = None
    return {"saved": True, "replaced": replaced, "target_index": target_index,
            "train_job": job.get("job_id") if isinstance(job, dict) else None}


def _own_choice(r):
    """Whether this route was his own pick, which no one confirmed. Those are never trained on."""
    source = str(r.get("source") or "route")
    # A fix corrects the answer. It does not say that the index was right.
    return source.startswith(("route", "correction:fix"))


def router_training_pairs(limit=64):
    """Balanced router pairs: round-robin across target indices, newest first."""
    groups = {}
    order = []
    recs = [r for r in _router_records() if r.get("type") == "router_example" and not r.get("excluded") and not _own_choice(r)
            and (r.get("prompt") or "").strip() and (r.get("ideal_reply") or "").strip()]
    recs.sort(key=lambda r: float(r.get("updated") or 0.0), reverse=True)
    seen = set()
    there = set(e.get("id") for e in weight_index.list_indices())       # not to one that was deleted
    for r in recs:
        norm = r.get("norm") or normalize_route_text(r.get("prompt"))
        tgt = r.get("target_index") or "general"
        if norm in seen or tgt not in there:
            continue
        seen.add(norm)
        if tgt not in groups:
            groups[tgt] = []
            order.append(tgt)
        groups[tgt].append({"prompt": r["prompt"].strip(), "reply": r["ideal_reply"].strip(),
                            "source": r.get("source") or "route", "target_index": tgt})
    out = []
    while len(out) < limit and any(groups[t] for t in order):
        for t in order:
            if groups[t] and len(out) < limit:
                out.append(groups[t].pop(0))
    return out


def router_pending_count():
    n = 0
    for r in _router_records():
        if r.get("type") == "router_example" and not r.get("trained") and not r.get("excluded") and not _own_choice(r):
            n += 1
    return n


def mark_router_examples_trained():
    with _ROUTER_LOG_LOCK:
        records = _router_records()
        for r in records:
            if r.get("type") == "router_example":
                r["trained"] = True
        _rewrite_router_records(records)


def _router_job_pending():
    try:
        for j in lora_trainer.active_jobs():
            if j.get("index") == "router" and j.get("state") in ("queued", "running"):
                return True
    except Exception:
        pass
    return False


def router_job(job, reason):
    """Grade the router and train it on what it gets wrong, see experts.py."""
    import experts
    try:
        res = experts.train_router(job, reason)
        if res.get("ok"):
            _ROUTER_IDLE_LAST_PENDING[0] = 0
            fields = {} if res.get("steps") else {"outcome": "rejected"} if res.get("rejected") else {}
            lora_trainer.update_job(job, state="done", finished=lora_trainer._now(), result=res, message=res.get("text"), **fields)
        else:
            lora_trainer._finish_train_result(job, res, "", "Router training failed")
    except Exception as e:
        lora_trainer.update_job(job, state="error", finished=lora_trainer._now(), error=str(e), message="Router training failed: %s" % e)


def maybe_train_router(force=False):
    """Queue a low-priority text-only router LoRA job once enough new examples exist."""
    every = router_train_every()
    if every <= 0 and not force:
        return None
    if not force and router_pending_count() < every:
        return None
    if not lora_trainer.trainer_binary():
        return None
    if lora_trainer.shutdown_requested():
        return None
    if _router_job_pending():
        return None
    if len(router_training_pairs()) < 2:
        return None

    def worker(job):
        router_job(job, "router auto training")

    job, _q, _p = lora_trainer.submit_job("router", "router_train", worker, source="router")
    return job


# ------------------------------------------------------------------ idle router training (cross-index balanced batch)

def _router_env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def router_catalog_signature():
    """Stable signature of the non-router index catalog."""
    import hashlib
    ids = sorted(set(str(e.get("id")) for e in weight_index.list_indices()
                     if e.get("id") and e.get("id") not in weight_index.UNROUTED))
    return hashlib.sha1("|".join(ids).encode("utf-8")).hexdigest()[:16]


def _router_has_lora():
    entry = weight_index.get_index("router") or {}
    for key in ("path", "lora_path"):
        p = entry.get(key) or ""
        if p and os.path.isfile(os.path.expanduser(str(p))):
            return True
    return False


def _infer_use_vision(entry, rec):
    iid = entry.get("id")
    if iid in ("vision_scene", "vision_overlay"):
        return True
    if "camera" in (entry.get("tools") or []):
        return True
    if rec.get("image_emb") or rec.get("image_path") or rec.get("had_image"):
        return True
    return False


def _dataset_prompt_groups(exclude_norms):
    """Per-index lists of (prompt, use_vision) from real logged user prompts, newest first."""
    groups = {}
    order = []
    seen = set(exclude_norms)
    for entry in weight_index.list_indices():
        iid = entry.get("id")
        if not iid or iid in weight_index.UNROUTED:
            continue
        recs = weight_index.load_examples(iid)
        items = []
        for rec in reversed(recs):
            prompt = (rec.get("prompt") or "").strip()
            if rec.get("type") not in ("good", "correction", "fix_model_example", "web_learn_example") or lora_trainer.own_guess(rec) \
                    or str(rec.get("source")).endswith("_fix_model_batch"):
                continue       # no one confirmed that it belongs here
            if len(prompt) < 3:
                continue
            norm = normalize_route_text(prompt)
            if not norm or len(norm) < 3 or norm in seen:
                continue
            seen.add(norm)
            items.append((prompt, _infer_use_vision(entry, rec)))
        if items:
            groups[iid] = items
            order.append(iid)
    return groups, order


def build_router_training_pairs(max_pairs=24):
    """Balanced router batch: logged routes/corrections + real prompts from every index.

    Logged routing examples come first (new ones, then corrections and newer ones), then
    prompts sampled round-robin across all non-router index datasets.
    """
    out = []
    seen = set()
    logged = [r for r in _router_records() if r.get("type") == "router_example" and not r.get("excluded") and not _own_choice(r)
              and (r.get("prompt") or "").strip() and (r.get("ideal_reply") or "").strip()]
    logged.sort(key=lambda r: (0 if r.get("trained") else 1, 1 if r.get("corrected") else 0, float(r.get("updated") or 0.0)), reverse=True)
    logged_pairs = []
    there = set(n for e in weight_index.list_indices() for n in (e.get("id"), e.get("name")))       # once, not for each of them: it is read from the disk
    for r in logged:
        norm = r.get("norm") or normalize_route_text(r.get("prompt"))
        if not norm or norm in seen:
            continue
        try:
            tgt = json.loads(r["ideal_reply"]).get("index")
        except (ValueError, AttributeError):
            tgt = r.get("target_index")
        if not tgt or tgt in weight_index.UNROUTED or tgt not in there:
            continue
        seen.add(norm)
        logged_pairs.append({"prompt": r["prompt"].strip(), "reply": r["ideal_reply"].strip(),
                             "source": r.get("source") or "route", "target_index": tgt})
    # Balance logged routes across targets too.
    groups = {}
    order = []
    for p in logged_pairs:
        t = p["target_index"]
        if t not in groups:
            groups[t] = []
            order.append(t)
        groups[t].append(p)
    while len(out) < max_pairs and any(groups[t] for t in order):
        for t in order:
            if groups[t] and len(out) < max_pairs:
                out.append(groups[t].pop(0))
    if len(out) >= max_pairs:
        return out
    dgroups, dorder = _dataset_prompt_groups(seen)
    while len(out) < max_pairs and any(dgroups[t] for t in dorder):
        for t in dorder:
            if dgroups[t] and len(out) < max_pairs:
                prompt, uv = dgroups[t].pop(0)
                out.append({"prompt": prompt, "reply": json.dumps({"index": t, "use_vision": bool(uv)}),
                            "source": "index_dataset", "target_index": t})
    return out


def record_router_catalog_sig():
    sig = router_catalog_signature()
    with weight_index._LOCK:
        data = weight_index._read()
        for e in data.get("adapters", []):
            if e.get("id") == "router":
                e["router_catalog_sig"] = sig
                e["router_idle_trained_at"] = time.time()
                break
        weight_index._write(data)
    return sig


_ROUTER_IDLE_LAST_ATTEMPT = [0.0]
_ROUTER_IDLE_LAST_SIG = [None]
_ROUTER_IDLE_LAST_PENDING = [0]


def router_idle_cooldown_s():
    return max(0.0, float(_router_env_int("AGENT_ROUTER_IDLE_COOLDOWN_S", 1800)))


def router_needs_idle_training(now=None, user_active=None):
    """Whether the router should train now during idle time. Returns (needed, reason)."""
    now = time.time() if now is None else float(now)
    if user_active is None:
        try:
            import trt_detector
            user_active = trt_detector.is_user_active(now)
        except Exception:
            user_active = False
    if user_active:
        return False, "user_active"
    if lora_trainer.training_busy():
        return False, "training"
    if _router_job_pending():
        return False, "router_queued"
    if not lora_trainer.trainer_binary():
        return False, "no_trainer"
    weight_index.ensure_router_index()
    entry = weight_index.get_index("router") or {}
    min_pairs = max(1, _router_env_int("AGENT_ROUTER_MIN_IDLE_PAIRS", 4))
    min_new = max(1, _router_env_int("AGENT_ROUTER_IDLE_MIN_NEW", 2))
    sig = router_catalog_signature()
    last = float(_ROUTER_IDLE_LAST_ATTEMPT[0] or 0.0)
    if last and now - last < router_idle_cooldown_s():
        # During cooldown only retry if something actually changed (new routes or catalog).
        # Examples that were there at the last attempt are not new: a failed run would repeat at once.
        if router_pending_count() - _ROUTER_IDLE_LAST_PENDING[0] < min_new and sig == _ROUTER_IDLE_LAST_SIG[0]:
            return False, "cooldown"
    pairs = None
    if not _router_has_lora():
        pairs = build_router_training_pairs()
        if len(pairs) >= min_pairs:
            return True, "no_router_lora"
    if router_pending_count() >= min_new:
        return True, "new_routes"
    import experts
    if experts.router_left():
        return True, "still_wrong"
    stored = entry.get("router_catalog_sig")
    if _router_has_lora() and stored != sig:
        if pairs is None:
            pairs = build_router_training_pairs()
        if len(pairs) >= min_pairs:
            return True, "catalog_changed"
    return False, "up_to_date"


def start_idle_router_training(now=None):
    """Queue a low-priority router training job on the balanced cross-index batch."""
    now = time.time() if now is None else float(now)
    if _router_job_pending() or lora_trainer.shutdown_requested():
        return None
    pairs = build_router_training_pairs()
    if len(pairs) < 2:
        return None
    _ROUTER_IDLE_LAST_ATTEMPT[0] = now
    _ROUTER_IDLE_LAST_SIG[0] = router_catalog_signature()
    _ROUTER_IDLE_LAST_PENDING[0] = router_pending_count()

    def worker(job):
        router_job(job, "router idle training")

    job, _q, _p = lora_trainer.submit_job("router", "router_train", worker, source="router")
    job["idle_router"] = True
    return job
