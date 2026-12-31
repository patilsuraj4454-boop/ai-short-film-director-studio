"""Data models for a short-film / animatic plan.

Everything here is a plain dataclass so a plan can be serialised to JSON
for the dashboard, exported as a shot list, or handed to a future
image / video generation step without any framework in between.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Character:
    """A character plus the deterministic consistency seed for them.

    The same name always yields the same seed, palette and face
    parameters, which is exactly what a diffusion pipeline would need
    (fixed seed + reference description) to keep a face recognisable
    from shot to shot.
    """

    name: str
    role: str
    seed: int
    palette: list[str]
    skin_tone: str
    hair_style: str
    hair_colour: str
    eye_spacing: float
    jaw_width: float
    accessory: str
    wardrobe: str
    reference_prompt: str


@dataclass
class Shot:
    number: int
    scene_number: int
    shot_size: str          # wide / medium / close-up / extreme close-up
    camera_angle: str       # eye-level / low angle / high angle / over-shoulder
    camera_movement: str    # static / pan left / dolly in / tracking ...
    lens_mm: int
    action: str
    dialogue: str
    speaker: str
    lighting: str
    duration_seconds: float
    characters: list[str] = field(default_factory=list)
    transition: str = "cut"


@dataclass
class Scene:
    number: int
    heading: str            # e.g. "EXT. RAILWAY STATION - DUSK"
    location: str
    time_of_day: str
    beat: str               # opening / inciting / confrontation / climax / resolution
    summary: str
    mood: str
    shots: list[Shot] = field(default_factory=list)


@dataclass
class FilmPlan:
    title: str
    logline: str
    story: str
    language: str           # "marathi" | "english" | "mixed"
    mood: str
    mood_confidence: float
    mood_scores: dict[str, float]
    characters: list[Character]
    scenes: list[Scene]
    music: dict
    pipeline: list[dict]

    @property
    def total_shots(self) -> int:
        return sum(len(scene.shots) for scene in self.scenes)

    @property
    def runtime_seconds(self) -> float:
        return round(
            sum(shot.duration_seconds for scene in self.scenes for shot in scene.shots), 1
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["total_scenes"] = len(self.scenes)
        data["total_shots"] = self.total_shots
        data["runtime_seconds"] = self.runtime_seconds
        return data
