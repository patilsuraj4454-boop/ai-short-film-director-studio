import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from film_director.characters import build_characters, make_character
from film_director.export import plan_to_json, plan_to_markdown, shot_list_rows
from film_director.mood import MoodClassifier, detect_language
from film_director.planner import plan_film, split_beats

STORY = (
    "Meera returns to her village after ten years in the city. "
    "At the railway station in the rain she meets Aarav, her childhood friend. "
    "Aaji is waiting at the old family home with stories and hot chai. "
    "Together they decide to repair the house and stay for the festival."
)


class MoodTests(unittest.TestCase):
    def setUp(self):
        self.classifier = MoodClassifier()

    def test_suspense_story(self):
        mood, confidence, scores = self.classifier.classify(
            "A detective follows a shadow through dark alleys at midnight, "
            "hearing footsteps and a mysterious knocking behind a locked door.")
        self.assertEqual(mood, "suspense")
        self.assertGreater(confidence, 0.2)
        self.assertEqual(set(scores), {"joyful", "romantic", "melancholic",
                                       "suspense", "heroic", "nostalgic"})

    def test_joyful_story(self):
        mood, _, _ = self.classifier.classify(
            "Children laugh and dance in the rain at the festival, "
            "celebrating with music, sweets and smiling friends.")
        self.assertEqual(mood, "joyful")

    def test_marathi_melancholic(self):
        mood, _, _ = self.classifier.classify(
            "Aaji ekteech basli ahe ani junya athavani madhe radte ahe")
        self.assertEqual(mood, "melancholic")

    def test_empty_text_falls_back(self):
        mood, confidence, _ = self.classifier.classify("xyzzy plugh")
        self.assertIn(mood, self.classifier.centroids)
        self.assertGreaterEqual(confidence, 0.0)

    def test_language_detection(self):
        self.assertEqual(detect_language("Aaji gharat basli ahe ani radte ahe"), "marathi")
        self.assertEqual(detect_language("She walked to the station."), "english")


class CharacterTests(unittest.TestCase):
    def test_seed_is_deterministic(self):
        first, second = make_character("Meera", "protagonist"), make_character("Meera", "protagonist")
        self.assertEqual(first.seed, second.seed)
        self.assertEqual(first.palette, second.palette)
        self.assertEqual(first.face_params if hasattr(first, "face_params") else first.eye_spacing,
                         second.eye_spacing)

    def test_different_names_different_seeds(self):
        self.assertNotEqual(make_character("Meera", "protagonist").seed,
                            make_character("Aarav", "co-lead").seed)

    def test_names_extracted_from_story(self):
        names = [c.name for c in build_characters(STORY)]
        self.assertIn("Meera", names)
        self.assertIn("Aarav", names)

    def test_reference_prompt_carries_seed(self):
        character = make_character("Kabir", "protagonist")
        self.assertIn(str(character.seed), character.reference_prompt)


class PlannerTests(unittest.TestCase):
    def test_full_plan_structure(self):
        plan = plan_film(STORY)
        self.assertEqual(len(plan.scenes), 5)
        self.assertEqual(plan.total_shots, 15)
        self.assertGreater(plan.runtime_seconds, 30)
        self.assertTrue(plan.title)
        self.assertEqual([s.beat for s in plan.scenes],
                         ["opening", "inciting", "confrontation", "climax", "resolution"])

    def test_every_shot_has_camera_and_lighting(self):
        plan = plan_film(STORY)
        for scene in plan.scenes:
            self.assertTrue(scene.heading.startswith(("INT.", "EXT.")))
            for shot in scene.shots:
                self.assertTrue(shot.camera_angle)
                self.assertTrue(shot.camera_movement)
                self.assertIn(shot.lens_mm, (24, 35, 50, 85))
                self.assertTrue(shot.lighting)
                self.assertGreater(shot.duration_seconds, 0)

    def test_dialogue_present_and_attributed(self):
        plan = plan_film(STORY)
        lines = [s for scene in plan.scenes for s in scene.shots if s.dialogue]
        self.assertEqual(len(lines), 5)
        self.assertTrue(all(s.speaker for s in lines))

    def test_pipeline_layers_reported(self):
        plan = plan_film(STORY)
        layers = [step["layer"] for step in plan.pipeline]
        self.assertEqual(layers, ["parse", "mood", "characters", "shots",
                                  "lighting", "music", "animatic"])

    def test_music_brief_matches_mood(self):
        plan = plan_film(STORY)
        self.assertEqual(plan.music["mood"], plan.mood)
        self.assertEqual(len(plan.music["scale"]), 4)

    def test_short_prompt_still_plans(self):
        plan = plan_film("Aaji waits at home. Her grandson returns.")
        self.assertEqual(plan.total_shots, 15)

    def test_empty_and_oversized_story_rejected(self):
        with self.assertRaises(ValueError):
            plan_film("   ")
        with self.assertRaises(ValueError):
            plan_film("x" * 5000)

    def test_split_beats(self):
        self.assertEqual(len(split_beats("One line here. Another line!\nThird line?")), 3)

    def test_plan_is_json_serialisable(self):
        data = json.loads(plan_to_json(plan_film(STORY)))
        self.assertEqual(data["total_shots"], 15)
        self.assertIn("characters", data)


class ExportTests(unittest.TestCase):
    def test_shot_list_rows_flat(self):
        rows = shot_list_rows(plan_film(STORY))
        self.assertEqual(len(rows), 15)
        self.assertEqual(rows[0]["shot"], 1)
        self.assertIn("lens_mm", rows[0])

    def test_markdown_contains_shot_table(self):
        markdown = plan_to_markdown(plan_film(STORY))
        self.assertIn("## Shot list", markdown)
        self.assertIn("seed", markdown)
        self.assertIn("Music brief", markdown)


if __name__ == "__main__":
    unittest.main()
