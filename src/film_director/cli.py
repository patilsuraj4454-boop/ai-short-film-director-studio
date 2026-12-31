"""Command-line interface.

Examples:
    PYTHONPATH=src python3 -m film_director --demo
    PYTHONPATH=src python3 -m film_director --story "Aaji ..." --format json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .export import plan_to_json, plan_to_markdown
from .planner import plan_film

DEMO_STORY = (
    "Meera returns to her village after ten years in the city. "
    "At the railway station in the rain she meets Aarav, her childhood friend. "
    "Aaji is waiting at the old family home with stories and hot chai. "
    "Together they decide to repair the house and stay for the festival."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="film_director",
        description="Turn a 3-4 line story prompt into a short-film shot plan.",
    )
    parser.add_argument("--story", help="story prompt text (Marathi or English)")
    parser.add_argument("--story-file", help="read the story prompt from a text file")
    parser.add_argument("--demo", action="store_true", help="use the bundled demo story")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--out", help="write output to this file instead of stdout")
    args = parser.parse_args(argv)

    if args.demo:
        story = DEMO_STORY
    elif args.story_file:
        story = Path(args.story_file).read_text(encoding="utf-8")
    elif args.story:
        story = args.story
    else:
        parser.error("give --story, --story-file or --demo")

    try:
        plan = plan_film(story)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    output = plan_to_json(plan) if args.format == "json" else plan_to_markdown(plan)
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
        print(f"wrote {args.out} ({plan.total_shots} shots, mood={plan.mood})")
    else:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
