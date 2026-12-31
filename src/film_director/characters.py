"""Character extraction and deterministic consistency seeds.

Real character consistency in AI film tools comes from a fixed seed
plus a reference image / IP-Adapter / LoRA per character.  This module
produces the local equivalent: the same character name always maps to
the same seed, colour palette and face parameters, so the storyboard
canvas draws the same person in every shot and an exported plan
carries a stable ``reference_prompt`` a diffusion API could consume.
"""
from __future__ import annotations

import hashlib
import random
import re

from .models import Character

KNOWN_NAMES = [
    "Aarav", "Meera", "Kabir", "Anaya", "Rohan", "Priya", "Arjun",
    "Sneha", "Vikram", "Kavya", "Rahul", "Pooja", "Suraj", "Rahi",
    "Aaji", "Ajoba", "Baba", "Tai", "Dada", "Maa", "Aai",
]
# Words that look like names after capitalisation but are not people.
NOT_NAMES = {
    "The", "A", "An", "In", "On", "At", "It", "He", "She", "They",
    "One", "But", "And", "When", "Then", "After", "Before", "Ext",
    "Int", "India", "Kolhapur", "Mumbai", "Pune", "Marathi", "English",
}
SKIN_TONES = ["#8d5524", "#a0662c", "#b07a45", "#c68642", "#e0ac69", "#f1c27d"]
HAIR_STYLES = ["short crop", "long braid", "wavy shoulder-length",
               "tied bun", "curly mop", "grey bun", "side-parted"]
HAIR_COLOURS = ["black", "dark brown", "salt-and-pepper grey", "henna-tinted"]
ACCESSORIES = ["round spectacles", "small nose ring", "wristwatch",
               "red thread bracelet", "canvas shoulder bag", "none",
               "silver earrings", "flat cap"]
WARDROBE = [
    "indigo kurta and jeans", "mustard saree with green border",
    "checked shirt and trousers", "white kurta-pyjama",
    "maroon salwar suit", "denim jacket over a tee",
    "simple cotton saree", "school uniform with backpack",
]
ROLES = ["protagonist", "co-lead", "supporting", "supporting"]


def _seed_for(name: str) -> int:
    digest = hashlib.sha256(name.strip().lower().encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _palette(rng: random.Random) -> list[str]:
    """Three harmonious HSL colours derived from the character seed."""
    base_hue = rng.randrange(0, 360)
    colours = []
    for offset, lightness in ((0, 45), (40, 60), (200, 35)):
        hue = (base_hue + offset) % 360
        colours.append(f"hsl({hue}, 55%, {lightness}%)")
    return colours


def make_character(name: str, role: str) -> Character:
    seed = _seed_for(name)
    rng = random.Random(seed)
    palette = _palette(rng)
    skin = rng.choice(SKIN_TONES)
    hair_style = rng.choice(HAIR_STYLES)
    hair_colour = rng.choice(HAIR_COLOURS)
    accessory = rng.choice(ACCESSORIES)
    wardrobe = rng.choice(WARDROBE)
    character = Character(
        name=name,
        role=role,
        seed=seed,
        palette=palette,
        skin_tone=skin,
        hair_style=hair_style,
        hair_colour=hair_colour,
        eye_spacing=round(rng.uniform(0.32, 0.44), 3),
        jaw_width=round(rng.uniform(0.55, 0.8), 3),
        accessory=accessory,
        wardrobe=wardrobe,
        reference_prompt="",
    )
    character.reference_prompt = (
        f"{name}, {role}, {hair_colour} {hair_style} hair, wearing "
        f"{wardrobe}, accessory: {accessory}, consistent character "
        f"reference, seed {seed}"
    )
    return character


def extract_character_names(story: str, limit: int = 4) -> list[str]:
    """Find likely character names: known names first, then capitalised
    words that recur or follow a speech/action verb."""
    found: list[str] = []
    lowered = story.lower()
    for name in KNOWN_NAMES:
        if re.search(rf"\b{re.escape(name.lower())}\b", lowered):
            found.append(name)
    for match in re.finditer(r"\b([A-Z][a-z]{2,})\b", story):
        word = match.group(1)
        # Skip sentence-initial words unless they appear again mid-sentence.
        occurrences = len(re.findall(rf"(?<![.!?]\s)\b{word}\b", story))
        if word not in NOT_NAMES and word not in found and occurrences >= 1:
            # A single capitalised word at position 0 is probably prose.
            if match.start() == 0 and story.count(word) == 1:
                continue
            found.append(word)
        if len(found) >= limit:
            break
    # Protagonist first: order by first mention in the story.
    found.sort(key=lambda name: lowered.find(name.lower()))
    if not found:
        found = ["Aarav", "Meera"]
    elif len(found) == 1:
        found.append("Meera" if found[0] != "Meera" else "Aarav")
    return found[:limit]


def build_characters(story: str) -> list[Character]:
    names = extract_character_names(story)
    return [
        make_character(name, ROLES[min(index, len(ROLES) - 1)])
        for index, name in enumerate(names)
    ]
