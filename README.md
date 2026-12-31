# AI Short-Film & Animatic Director Studio

Turn a 3–4 line story prompt (Marathi or English) into a complete
short-film plan — scenes, shots, dialogue, camera angles, lighting —
and watch it as an animated storyboard (animatic) with camera pan/zoom,
a synthesized background score and optional voiceover.

It runs **fully offline with zero dependencies** in local mode, and
switches on real production providers (LLM script polish, image
generation, image-to-video, studio TTS) when you add API keys.

## Quickstart

```bash
git clone <this-repo-url>
cd ai-short-film-director-studio
python app.py            # no pip install needed: stdlib only
```

Open http://localhost:8000 — the demo animatic loads automatically.
Write your own story, press **Direct my film**, then **Play animatic**.

With Docker instead:

```bash
docker build -t ai-short-film-director-studio .
docker run -p 8000:8000 ai-short-film-director-studio
```

CLI without the server:

```bash
PYTHONPATH=src python3 -m film_director --demo
PYTHONPATH=src python3 -m film_director --story "Aaji waits at home. Her grandson returns in the rain." --format json
python3 -m unittest discover -s tests -v
```

## API

| Endpoint | What it does |
|---|---|
| `GET /` | Dashboard (single-file, no CDN) |
| `GET /health`, `GET /api/health` | Liveness + which providers are configured (booleans only) |
| `GET /api/status` | Provider configuration status |
| `GET /api/demo` | Plan for the bundled demo story |
| `POST /api/plan` | `{"story": "..."}` → full shot plan JSON. If API keys are configured, one production pass also runs (see below); send `{"use_providers": false}` to stay local |

Input is size-validated (story ≤ 4000 chars, body ≤ 64 KB by default);
`HOST` / `PORT` come from the environment.

## What actually runs (local mode, no keys)

- **TF-IDF mood classifier** (`src/film_director/mood.py`) — a real,
  small ML model trained at startup on bundled example loglines
  (English + Roman-script Marathi). It classifies the story into
  joyful / romantic / melancholic / suspense / heroic / nostalgic with
  a confidence score, and that mood drives lighting, music and colour.
- **Rule-based director** (`planner.py`) — expands the prompt onto a
  five-act structure (opening → inciting → confrontation → climax →
  resolution), detects locations/times, and plans 3 shots per scene
  (establishing wide, main action/dialogue shot, reaction close-up)
  with shot size, camera angle, movement, lens (24–85mm), lighting
  design, duration and a dialogue line. Dialogue is template-based
  rehearsal draft (English or Roman Marathi), labelled as such.
- **Character consistency seeds** (`characters.py`) — each character
  name deterministically maps to a seed, colour palette, skin tone,
  hair, face parameters, accessory and wardrobe, plus a
  `reference_prompt`. The same seed draws the same person in every
  storyboard frame, and is exactly what a diffusion pipeline needs
  (fixed seed + reference) to keep faces consistent across shots.
- **Animated storyboard** (`dashboard.html`) — canvas playback with
  pan/zoom/dolly/handheld camera moves taken from the shot plan,
  subtitles, shot cards you can click to seek, a scrub bar, and a
  pipeline progress bar showing each layer as it completes.
- **WebAudio BGM synth** — background score generated in the browser
  from the mood's scale/tempo (no audio files).
- **Voiceover** — browser `speechSynthesis` when available
  (Marathi `mr-IN` for Marathi stories).
- **Export** — shot list as JSON download, or a print-friendly view.

Sample stories with expected moods live in `data/sample_stories.json`.

## Going to full production: add API keys

Copy `.env.example` to `.env` (or export the variables / set them in
your hosting panel), fill in the keys you have, and restart:

```bash
cp .env.example .env
# edit .env, then:
set -a; source .env; set +a
python app.py
```

| Key | Provider | What it upgrades |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI | Script polish (title/logline/dialogue as JSON) + scene-1 keyframe image. Models via `OPENAI_SCRIPT_MODEL`, `OPENAI_IMAGE_MODEL` |
| `REPLICATE_API_TOKEN` | Replicate | Image-to-video prediction from the generated keyframe (`REPLICATE_VIDEO_MODEL`) |
| `ELEVENLABS_API_KEY` | ElevenLabs | Expressive TTS voiceover (`ELEVENLABS_VOICE_ID`) |

How it behaves:

- `GET /api/status` (and `/health`) shows which providers are
  configured — booleans and model names only, **never key values**.
- `POST /api/plan` then runs **one call per configured provider**
  (script, keyframe, video, first dialogue line as TTS — predictable
  cost) and returns a `production` block with each result and its
  `source`. Any provider that is missing or fails falls back to the
  local implementation and says why, so the studio never hard-fails.
- All calls use stdlib `urllib` (`src/film_director/providers.py`);
  keys are read from the environment and sent only in the auth header
  of their own request. Tests mock the transport — no real keys or
  network in the test suite.

## Honest production blockers / limits

- Local dialogue is template-based; the LLM provider improves it, but
  a writer should still polish lines before a shoot.
- Character consistency locally is seed + palette + face parameters on
  a drawn storyboard. Photoreal consistency needs a diffusion model
  with IP-Adapter / LoRA / character-reference support, which the
  exported `reference_prompt` + seed are designed to feed.
- The video provider returns a prediction (poll `poll_url` if it is
  still processing); stitching per-shot clips, lip-sync and final
  editing/colour are downstream steps not included here.
- Music locally is a WebAudio synth sketch of the brief; a finished
  score needs a music-generation API or a composer, using the same
  `music` brief (key, tempo, instrumentation) the plan exports.
- Costs and rate limits of the external providers are the operator's
  responsibility; `use_providers: false` keeps any request local.

## Project layout

```
app.py                     server: dashboard + JSON API
dashboard.html             single-file UI (canvas animatic, BGM, voice)
src/film_director/
  mood.py                  TF-IDF mood classifier + music briefs
  planner.py               five-act scene/shot/camera/lighting planner
  characters.py            character extraction + consistency seeds
  providers.py             OpenAI / Replicate / ElevenLabs + local fallback
  export.py                shot-list JSON / Markdown
  cli.py, models.py
data/sample_stories.json   sample prompts with expected moods
tests/                     unittest suite (providers mocked, no network)
Dockerfile                 python:3.11-slim, non-root
```
