"""Shot-list export: JSON (machine) and Markdown (print / share)."""
from __future__ import annotations

import json

from .models import FilmPlan


def plan_to_json(plan: FilmPlan) -> str:
    return json.dumps(plan.to_dict(), indent=2, ensure_ascii=False)


def shot_list_rows(plan: FilmPlan) -> list[dict]:
    """Flat shot list, the shape a production spreadsheet would use."""
    rows = []
    for scene in plan.scenes:
        for shot in scene.shots:
            rows.append({
                "shot": shot.number,
                "scene": scene.number,
                "heading": scene.heading,
                "beat": scene.beat,
                "size": shot.shot_size,
                "angle": shot.camera_angle,
                "movement": shot.camera_movement,
                "lens_mm": shot.lens_mm,
                "characters": ", ".join(shot.characters),
                "action": shot.action,
                "dialogue": (f"{shot.speaker}: {shot.dialogue}"
                             if shot.dialogue else ""),
                "lighting": shot.lighting,
                "duration_seconds": shot.duration_seconds,
                "transition": shot.transition,
            })
    return rows


def plan_to_markdown(plan: FilmPlan) -> str:
    lines = [
        f"# {plan.title}",
        "",
        f"**Logline:** {plan.logline}",
        f"**Mood:** {plan.mood} (TF-IDF confidence {plan.mood_confidence:.2f})  ",
        f"**Runtime (animatic):** {plan.runtime_seconds:.0f}s · "
        f"{len(plan.scenes)} scenes · {plan.total_shots} shots",
        "",
        "## Characters (consistency seeds)",
        "",
    ]
    for character in plan.characters:
        lines.append(
            f"- **{character.name}** ({character.role}) — seed `{character.seed}`, "
            f"{character.hair_colour} {character.hair_style} hair, "
            f"{character.wardrobe}, accessory: {character.accessory}"
        )
    lines += ["", "## Shot list", "",
              "| # | Scene | Size | Angle | Movement | Lens | Action / Dialogue | Sec |",
              "|---|-------|------|-------|----------|------|-------------------|-----|"]
    for row in shot_list_rows(plan):
        text = row["action"]
        if row["dialogue"]:
            text += f" — *{row['dialogue']}*"
        text = text.replace("|", "/")
        lines.append(
            f"| {row['shot']} | {row['scene']} | {row['size']} | {row['angle']} | "
            f"{row['movement']} | {row['lens_mm']}mm | {text} | {row['duration_seconds']} |"
        )
    lines += [
        "",
        "## Music brief",
        "",
        f"{plan.music['brief']} Key: {plan.music['key']}, "
        f"{plan.music['tempo_bpm']} BPM, {plan.music['instrument']}.",
        "",
        "_Dialogue lines are rehearsal drafts from templates; polish before shoot._",
        "",
    ]
    return "\n".join(lines)
