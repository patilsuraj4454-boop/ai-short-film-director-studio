"""Optional production providers: LLM script, image, video and TTS.

The studio runs fully offline with local implementations.  When API
keys are present in the environment, this module calls the real
services with the standard library only (``urllib``); when a key is
absent — or a call fails — it falls back to the local result and says
so in the returned ``source`` field.  Keys are read from the
environment, are only ever placed in the Authorization header of the
request they belong to, and are never logged or returned.

Providers
---------
OPENAI_API_KEY      script polish (chat completions) + keyframe image
REPLICATE_API_TOKEN image-to-video prediction
ELEVENLABS_API_KEY  expressive text-to-speech

Model names can be overridden with OPENAI_SCRIPT_MODEL,
OPENAI_IMAGE_MODEL, REPLICATE_VIDEO_MODEL and ELEVENLABS_VOICE_ID.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from typing import Callable, Mapping

# transport(url, headers, body_bytes) -> (status, headers, body_bytes)
Transport = Callable[[str, dict, bytes], tuple[int, dict, bytes]]

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_IMAGE_URL = "https://api.openai.com/v1/images/generations"
REPLICATE_PREDICTIONS_URL = "https://api.replicate.com/v1/predictions"
ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"

DEFAULTS = {
    "OPENAI_SCRIPT_MODEL": "gpt-4o-mini",
    "OPENAI_IMAGE_MODEL": "gpt-image-1",
    "REPLICATE_VIDEO_MODEL": "minimax/video-01",
    "ELEVENLABS_VOICE_ID": "21m00Tcm4TlvDq8ikWAM",
}


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _setting(env: Mapping[str, str], name: str) -> str:
    return env.get(name) or DEFAULTS[name]


def provider_status(env: Mapping[str, str] | None = None) -> dict:
    """Which providers are configured.  Booleans only — never key values."""
    env = _env(env)
    return {
        "openai_script": bool(env.get("OPENAI_API_KEY")),
        "openai_image": bool(env.get("OPENAI_API_KEY")),
        "replicate_video": bool(env.get("REPLICATE_API_TOKEN")),
        "elevenlabs_tts": bool(env.get("ELEVENLABS_API_KEY")),
        "models": {
            "script": _setting(env, "OPENAI_SCRIPT_MODEL"),
            "image": _setting(env, "OPENAI_IMAGE_MODEL"),
            "video": _setting(env, "REPLICATE_VIDEO_MODEL"),
            "voice_id": _setting(env, "ELEVENLABS_VOICE_ID"),
        },
        "mode": "production" if any(
            env.get(k) for k in
            ("OPENAI_API_KEY", "REPLICATE_API_TOKEN", "ELEVENLABS_API_KEY")
        ) else "local",
    }


def default_transport(url: str, headers: dict, body: bytes,
                      timeout: float = 60.0) -> tuple[int, dict, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:  # surface status, body may explain
        return exc.code, dict(exc.headers or {}), exc.read()


def _post_json(url: str, headers: dict, payload: dict,
               transport: Transport) -> dict:
    status, _headers, body = transport(
        url, {**headers, "Content-Type": "application/json"},
        json.dumps(payload).encode("utf-8"),
    )
    if status >= 400:
        raise RuntimeError(f"provider returned HTTP {status}")
    return json.loads(body.decode("utf-8"))


# ---------------------------------------------------------------- script LLM
def build_script_request(story: str, plan: dict, env=None) -> dict:
    env = _env(env)
    scenes = [
        {"scene": s["number"], "heading": s["heading"], "beat": s["beat"]}
        for s in plan.get("scenes", [])
    ]
    return {
        "model": _setting(env, "OPENAI_SCRIPT_MODEL"),
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": (
                "You are a short-film screenwriter. Reply with JSON only: "
                '{"title": str, "logline": str, "dialogue": '
                '[{"scene": int, "speaker": str, "line": str}]}. '
                "Keep the given scene structure and character names.")},
            {"role": "user", "content": json.dumps({
                "story": story, "mood": plan.get("mood"),
                "characters": [c["name"] for c in plan.get("characters", [])],
                "scenes": scenes,
            })},
        ],
    }


def parse_script_response(data: dict) -> dict:
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content) if isinstance(content, str) else content
    dialogue = [
        {"scene": int(d.get("scene", 0)), "speaker": str(d.get("speaker", "")),
         "line": str(d.get("line", ""))}
        for d in parsed.get("dialogue", []) if d.get("line")
    ]
    return {"title": str(parsed.get("title", "")),
            "logline": str(parsed.get("logline", "")), "dialogue": dialogue}


def polish_script(story: str, plan: dict, env=None,
                  transport: Transport = default_transport) -> dict:
    env = _env(env)
    if not env.get("OPENAI_API_KEY"):
        return {"source": "local", "reason": "OPENAI_API_KEY not set",
                "title": plan.get("title", ""), "logline": plan.get("logline", ""),
                "dialogue": []}
    try:
        data = _post_json(
            OPENAI_CHAT_URL,
            {"Authorization": f"Bearer {env['OPENAI_API_KEY']}"},
            build_script_request(story, plan, env), transport)
        return {"source": "openai", **parse_script_response(data)}
    except Exception as exc:  # graceful fallback, never leak the key
        return {"source": "local", "reason": f"script provider failed: {exc}",
                "title": plan.get("title", ""), "logline": plan.get("logline", ""),
                "dialogue": []}


# ---------------------------------------------------------------- image gen
def build_image_request(prompt: str, env=None) -> dict:
    env = _env(env)
    return {"model": _setting(env, "OPENAI_IMAGE_MODEL"), "prompt": prompt,
            "size": "1536x1024", "n": 1}


def parse_image_response(data: dict) -> dict:
    item = (data.get("data") or [{}])[0]
    if item.get("url"):
        return {"image_url": item["url"]}
    if item.get("b64_json"):
        return {"image_base64": item["b64_json"]}
    raise ValueError("image response contained no url or b64_json")


def generate_keyframe(prompt: str, env=None,
                      transport: Transport = default_transport) -> dict:
    env = _env(env)
    if not env.get("OPENAI_API_KEY"):
        return {"source": "local", "reason": "OPENAI_API_KEY not set",
                "prompt": prompt, "image_url": None}
    try:
        data = _post_json(
            OPENAI_IMAGE_URL,
            {"Authorization": f"Bearer {env['OPENAI_API_KEY']}"},
            build_image_request(prompt, env), transport)
        return {"source": "openai", "prompt": prompt, **parse_image_response(data)}
    except Exception as exc:
        return {"source": "local", "reason": f"image provider failed: {exc}",
                "prompt": prompt, "image_url": None}


# ------------------------------------------------------------- image-to-video
def build_video_request(prompt: str, image_url: str | None, env=None) -> dict:
    env = _env(env)
    video_input: dict = {"prompt": prompt}
    if image_url:
        video_input["first_frame_image"] = image_url
    return {"model": _setting(env, "REPLICATE_VIDEO_MODEL"), "input": video_input}


def parse_video_response(data: dict) -> dict:
    output = data.get("output")
    video_url = output[0] if isinstance(output, list) and output else output
    return {"prediction_id": data.get("id"), "status": data.get("status"),
            "video_url": video_url if isinstance(video_url, str) else None,
            "poll_url": (data.get("urls") or {}).get("get")}


def generate_video(prompt: str, image_url: str | None = None, env=None,
                   transport: Transport = default_transport) -> dict:
    env = _env(env)
    if not env.get("REPLICATE_API_TOKEN"):
        return {"source": "local", "reason": "REPLICATE_API_TOKEN not set",
                "prompt": prompt, "video_url": None,
                "note": "dashboard canvas animatic is the local preview"}
    try:
        data = _post_json(
            REPLICATE_PREDICTIONS_URL,
            {"Authorization": f"Bearer {env['REPLICATE_API_TOKEN']}",
             "Prefer": "wait"},
            build_video_request(prompt, image_url, env), transport)
        return {"source": "replicate", "prompt": prompt, **parse_video_response(data)}
    except Exception as exc:
        return {"source": "local", "reason": f"video provider failed: {exc}",
                "prompt": prompt, "video_url": None}


# ---------------------------------------------------------------------- TTS
def build_tts_request(text: str, env=None) -> dict:
    return {"text": text, "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}}


def synthesize_speech(text: str, env=None,
                      transport: Transport = default_transport) -> dict:
    env = _env(env)
    if not env.get("ELEVENLABS_API_KEY"):
        return {"source": "local", "reason": "ELEVENLABS_API_KEY not set",
                "text": text, "audio_base64": None,
                "note": "dashboard uses browser speechSynthesis when available"}
    url = ELEVENLABS_TTS_URL.format(voice_id=_setting(env, "ELEVENLABS_VOICE_ID"))
    try:
        status, headers, body = transport(
            url,
            {"xi-api-key": env["ELEVENLABS_API_KEY"],
             "Content-Type": "application/json", "Accept": "audio/mpeg"},
            json.dumps(build_tts_request(text, env)).encode("utf-8"))
        if status >= 400 or not body:
            raise RuntimeError(f"provider returned HTTP {status}")
        return {"source": "elevenlabs", "text": text,
                "content_type": headers.get("Content-Type", "audio/mpeg"),
                "audio_base64": base64.b64encode(body).decode("ascii")}
    except Exception as exc:
        return {"source": "local", "reason": f"TTS provider failed: {exc}",
                "text": text, "audio_base64": None}


# ------------------------------------------------------------------ pipeline
def enhance_plan(story: str, plan: dict, env=None,
                 transport: Transport = default_transport) -> dict:
    """Run each configured provider once; local fallback for the rest.

    One call per provider (script polish, scene-1 keyframe, one video
    prediction from that keyframe, first dialogue line as TTS) keeps
    cost predictable.  Returns a ``production`` block for the plan.
    """
    env = _env(env)
    first_scene = (plan.get("scenes") or [{}])[0]
    characters = ", ".join(c.get("reference_prompt", c["name"])
                           for c in plan.get("characters", []))
    keyframe_prompt = (
        f"Cinematic film still, {first_scene.get('heading', '')}, "
        f"mood {plan.get('mood')}, {characters}, "
        f"{plan.get('music', {}).get('brief', '')}")
    script = polish_script(story, plan, env, transport)
    keyframe = generate_keyframe(keyframe_prompt, env, transport)
    video = generate_video(
        f"Slow cinematic camera movement. {first_scene.get('summary', story)}",
        keyframe.get("image_url"), env, transport)
    first_line = ""
    for scene in plan.get("scenes", []):
        for shot in scene.get("shots", []):
            if shot.get("dialogue"):
                first_line = shot["dialogue"]
                break
        if first_line:
            break
    voice = synthesize_speech(first_line or plan.get("logline", ""), env, transport)
    return {"status": provider_status(env), "script": script,
            "keyframe": keyframe, "video": video, "voiceover": voice}
