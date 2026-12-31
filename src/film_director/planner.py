"""Rule-based director: story prompt -> scenes, shots, dialogue, light.

Pipeline (each stage is reported in ``FilmPlan.pipeline`` so the
dashboard can show a progress bar over the layers):

1. Parse the prompt into story beats (sentences / lines).
2. Classify mood with the TF-IDF model in :mod:`film_director.mood`.
3. Extract characters and assign consistency seeds.
4. Expand beats into a five-act short-film structure when the prompt
   is only 3-4 lines, which is the normal input.
5. For every scene, plan three shots (establishing wide, medium
   action/dialogue, close-up reaction) with camera angle, movement,
   lens, lighting and a dialogue line.
6. Attach a music brief for the mood.

Dialogue is template-based and labelled as such in the README: it is
a rehearsal draft a writer would polish, not generated screenwriting.
"""
from __future__ import annotations

import re

from .characters import build_characters
from .models import Character, FilmPlan, Scene, Shot
from .mood import MUSIC_BRIEFS, MoodClassifier, detect_language

MAX_STORY_CHARS = 4000
BEATS = ["opening", "inciting", "confrontation", "climax", "resolution"]

# keyword -> (location label, interior/exterior, default time)
LOCATIONS = [
    (("station", "train", "platform", "railway"), "RAILWAY STATION", "EXT", "dusk"),
    (("village", "gaav", "gav", "farm", "field", "sheti"), "VILLAGE FIELDS", "EXT", "morning"),
    (("rain", "paus", "monsoon", "pavsa"), "RAIN-SOAKED STREET", "EXT", "evening"),
    (("school", "classroom", "shala"), "SCHOOL COURTYARD", "EXT", "morning"),
    (("house", "home", "ghar", "kitchen", "aaji"), "OLD FAMILY HOME", "INT", "afternoon"),
    (("shop", "market", "bazaar", "dukan"), "MARKET LANE", "EXT", "morning"),
    (("river", "lake", "nadi", "talav", "flood"), "RIVERBANK", "EXT", "dawn"),
    (("city", "mumbai", "pune", "kolhapur", "street", "bus"), "CITY STREET", "EXT", "evening"),
    (("temple", "mandir", "church", "mosque"), "TEMPLE STEPS", "EXT", "dawn"),
    (("wedding", "lagna", "festival", "utsav"), "FESTIVAL GROUND", "EXT", "evening"),
    (("cinema", "theatre", "movie"), "OLD CINEMA HALL", "INT", "night"),
    (("night", "ratri", "midnight", "dark", "andhar"), "QUIET LANE", "EXT", "night"),
]
DEFAULT_LOCATION = ("SMALL-TOWN LANE", "EXT", "golden hour")

LIGHTING_BY_MOOD = {
    "joyful": "bright high-key daylight, warm bounce, saturated colour",
    "romantic": "golden-hour backlight, soft diffusion, gentle lens flare",
    "melancholic": "overcast window light, desaturated blues, deep shadows",
    "suspense": "low-key single practical light, hard shadows, teal darkness",
    "heroic": "low sun rim light, high contrast, dust in the light beams",
    "nostalgic": "warm tungsten practicals, slight haze, faded film tones",
}
CAMERA_BY_BEAT = {
    "opening": ("wide", "eye-level", "slow pan right", 24),
    "inciting": ("medium", "eye-level", "tracking shot", 35),
    "confrontation": ("medium close-up", "over-the-shoulder", "handheld, slight shake", 50),
    "climax": ("close-up", "low angle", "dolly in", 85),
    "resolution": ("wide", "high angle", "slow crane up / pull back", 24),
}

# Dialogue templates per beat, English and Roman-script Marathi.
# {a} = first character, {b} = second character.
DIALOGUE = {
    "english": {
        "opening": ("{a}", "Some days begin like any other. This was not one of them."),
        "inciting": ("{b}", "Wait. Look at this — everything is about to change."),
        "confrontation": ("{a}", "I cannot keep running from this. Not anymore."),
        "climax": ("{a}", "Whatever happens now, we face it together."),
        "resolution": ("{b}", "Maybe this is where our story really begins."),
    },
    "marathi": {
        "opening": ("{a}", "Kahi divas nehmisarkhe suru hotat. Ha divas tasa navhta."),
        "inciting": ("{b}", "Thamb. He bagh — sagla badalnara ahe ata."),
        "confrontation": ("{a}", "Mi ata palu shakat nahi. Ajun nahi."),
        "climax": ("{a}", "Ata je kahi hoil, apan doghe sobat samor jau."),
        "resolution": ("{b}", "Kadachit aapli goshta kharokhar ithech suru hote."),
    },
}
ACTION_BY_BEAT = {
    "opening": "{a} enters the frame and takes in the place; the world is established.",
    "inciting": "Something unexpected interrupts the routine; {b} reacts first.",
    "confrontation": "{a} and {b} face the problem directly; tension peaks in the exchange.",
    "climax": "The decisive choice is made; {a} acts and the outcome turns.",
    "resolution": "Quiet aftermath. {a} and {b} share a look that says what words cannot.",
}
BEAT_SUMMARY = {
    "opening": "Establish the world, the lead character and the everyday rhythm.",
    "inciting": "The event that breaks the routine and sets the story moving.",
    "confrontation": "The obstacle pushes back; the cost of the goal becomes clear.",
    "climax": "The turning point: a decision that cannot be taken back.",
    "resolution": "Emotional landing and a final image that lingers.",
}


def split_beats(story: str) -> list[str]:
    """Split a prompt into sentence/line beats, dropping empties."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", story.strip())
    return [part.strip() for part in parts if len(part.strip()) > 2]


def find_location(text: str) -> tuple[str, str, str]:
    lowered = text.lower()
    for keywords, label, interior, time_of_day in LOCATIONS:
        if any(keyword in lowered for keyword in keywords):
            return label, interior, time_of_day
    return DEFAULT_LOCATION


def make_title(story: str, mood: str, characters: list[Character]) -> str:
    beats = split_beats(story)
    if beats:
        words = re.findall(r"[A-Za-z']+", beats[0])[:5]
        if len(words) >= 3:
            return " ".join(word.capitalize() for word in words)
    return f"{characters[0].name} — A {mood.capitalize()} Short"


def _scene_shots(scene_number: int, beat: str, mood: str,
                 characters: list[Character], language: str,
                 summary: str) -> list[Shot]:
    a = characters[0].name
    b = characters[1].name if len(characters) > 1 else a
    names = [c.name for c in characters[:2]]
    lighting = LIGHTING_BY_MOOD[mood]
    lang_key = "marathi" if language in ("marathi", "mixed") else "english"
    speaker_tpl, line_tpl = DIALOGUE[lang_key][beat]
    speaker = speaker_tpl.format(a=a, b=b)
    dialogue = line_tpl.format(a=a, b=b)
    main_size, main_angle, main_move, main_lens = CAMERA_BY_BEAT[beat]
    plan = [
        # (size, angle, movement, lens, action, dialogue, speaker, seconds)
        ("wide", "eye-level", "slow pan right", 24,
         f"Establishing shot. {summary}", "", "", 4.0),
        (main_size, main_angle, main_move, main_lens,
         ACTION_BY_BEAT[beat].format(a=a, b=b), dialogue, speaker, 6.0),
        ("close-up", "eye-level", "static, shallow depth of field", 85,
         f"Reaction close-up on {b if speaker == a else a}; the emotion lands.",
         "", "", 3.5),
    ]
    shots = []
    for offset, (size, angle, move, lens, action, line, who, seconds) in enumerate(plan):
        shots.append(Shot(
            number=(scene_number - 1) * 3 + offset + 1,
            scene_number=scene_number,
            shot_size=size,
            camera_angle=angle,
            camera_movement=move,
            lens_mm=lens,
            action=action,
            dialogue=line,
            speaker=who,
            lighting=lighting,
            duration_seconds=seconds,
            characters=names,
            transition="dissolve" if beat == "resolution" and offset == 2 else "cut",
        ))
    return shots


def plan_film(story: str) -> FilmPlan:
    """Build a complete animatic plan from a 3-4 line story prompt."""
    if not story or not story.strip():
        raise ValueError("story prompt must not be empty")
    if len(story) > MAX_STORY_CHARS:
        raise ValueError(f"story prompt is limited to {MAX_STORY_CHARS} characters")
    story = story.strip()
    pipeline: list[dict] = []

    beats = split_beats(story)
    pipeline.append({"layer": "parse", "label": "Parse story beats",
                     "detail": f"{len(beats)} beat(s) found in the prompt", "status": "done"})

    mood, confidence, scores = MoodClassifier().classify(story)
    pipeline.append({"layer": "mood", "label": "TF-IDF mood classifier",
                     "detail": f"mood={mood} confidence={confidence:.2f}", "status": "done"})

    characters = build_characters(story)
    pipeline.append({"layer": "characters", "label": "Character consistency seeds",
                     "detail": ", ".join(f"{c.name}#{c.seed}" for c in characters),
                     "status": "done"})

    language = detect_language(story)
    # Map the prompt's own beats onto the five-act structure.  With
    # fewer beats than acts, later acts reuse the closing beat as
    # their story seed; with more, extra beats fold into the climax.
    scenes: list[Scene] = []
    for index, beat in enumerate(BEATS):
        seed_text = beats[min(index, len(beats) - 1)] if beats else story
        location, interior, time_of_day = find_location(seed_text + " " + story)
        heading = f"{interior}. {location} - {time_of_day.upper()}"
        summary = f"{BEAT_SUMMARY[beat]} Story seed: {seed_text}"
        scene = Scene(
            number=index + 1, heading=heading, location=location,
            time_of_day=time_of_day, beat=beat, summary=summary, mood=mood,
        )
        scene.shots = _scene_shots(index + 1, beat, mood, characters, language, summary)
        scenes.append(scene)
    pipeline.append({"layer": "shots", "label": "Scene / shot / camera planner",
                     "detail": f"{len(scenes)} scenes, {sum(len(s.shots) for s in scenes)} shots",
                     "status": "done"})
    pipeline.append({"layer": "lighting", "label": "Lighting design",
                     "detail": LIGHTING_BY_MOOD[mood], "status": "done"})

    music = dict(MUSIC_BRIEFS[mood])
    music["mood"] = mood
    pipeline.append({"layer": "music", "label": "Music brief (WebAudio synth in dashboard)",
                     "detail": f"{music['key']}, {music['tempo_bpm']} BPM, {music['instrument']}",
                     "status": "done"})
    pipeline.append({"layer": "animatic", "label": "Animatic playback",
                     "detail": "canvas storyboard with camera pan/zoom + voiceover",
                     "status": "ready"})

    logline = beats[0] if beats else story[:120]
    return FilmPlan(
        title=make_title(story, mood, characters),
        logline=logline,
        story=story,
        language=language,
        mood=mood,
        mood_confidence=confidence,
        mood_scores=scores,
        characters=characters,
        scenes=scenes,
        music=music,
        pipeline=pipeline,
    )
