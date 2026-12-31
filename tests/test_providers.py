"""Provider tests: no real keys, no network — mocked transport only."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from film_director.planner import plan_film
from film_director.providers import (
    build_image_request, build_script_request, build_tts_request,
    build_video_request, enhance_plan, generate_keyframe, generate_video,
    parse_image_response, parse_script_response, parse_video_response,
    polish_script, provider_status, synthesize_speech,
)

STORY = "Meera meets Aarav at the station in the rain. Aaji waits at home."
PLAN = plan_film(STORY).to_dict()
FAKE_ENV = {"OPENAI_API_KEY": "test-openai", "REPLICATE_API_TOKEN": "test-replicate",
            "ELEVENLABS_API_KEY": "test-eleven"}


def fake_transport_factory(responses):
    """Return a transport that replays canned (status, headers, body)."""
    calls = []

    def transport(url, headers, body):
        calls.append({"url": url, "headers": headers, "body": body})
        for marker, response in responses.items():
            if marker in url:
                return response
        raise AssertionError(f"unexpected url {url}")

    transport.calls = calls
    return transport


def json_response(payload, status=200):
    return status, {"Content-Type": "application/json"}, json.dumps(payload).encode()


class StatusTests(unittest.TestCase):
    def test_no_keys_means_local_mode(self):
        status = provider_status({})
        self.assertEqual(status["mode"], "local")
        self.assertFalse(any(status[k] for k in
                             ("openai_script", "openai_image",
                              "replicate_video", "elevenlabs_tts")))

    def test_status_never_contains_key_values(self):
        status = provider_status(FAKE_ENV)
        self.assertEqual(status["mode"], "production")
        self.assertNotIn("test-openai", json.dumps(status))
        self.assertNotIn("test-replicate", json.dumps(status))
        self.assertNotIn("test-eleven", json.dumps(status))


class FallbackTests(unittest.TestCase):
    def test_all_providers_fall_back_without_keys(self):
        self.assertEqual(polish_script(STORY, PLAN, env={})["source"], "local")
        self.assertEqual(generate_keyframe("a still", env={})["source"], "local")
        self.assertEqual(generate_video("pan", env={})["source"], "local")
        self.assertEqual(synthesize_speech("hello", env={})["source"], "local")

    def test_enhance_plan_local_mode(self):
        result = enhance_plan(STORY, PLAN, env={})
        self.assertEqual(result["status"]["mode"], "local")
        for key in ("script", "keyframe", "video", "voiceover"):
            self.assertEqual(result[key]["source"], "local")

    def test_provider_failure_falls_back(self):
        transport = fake_transport_factory(
            {"chat/completions": json_response({"error": "nope"}, status=500)})
        result = polish_script(STORY, PLAN, env=FAKE_ENV, transport=transport)
        self.assertEqual(result["source"], "local")
        self.assertIn("500", result["reason"])


class RequestBuildingTests(unittest.TestCase):
    def test_script_request_shape(self):
        request = build_script_request(STORY, PLAN, env={})
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertIn(STORY, request["messages"][1]["content"])

    def test_image_video_tts_request_shapes(self):
        self.assertEqual(build_image_request("still", env={})["n"], 1)
        video = build_video_request("pan", "https://img.example/x.png", env={})
        self.assertEqual(video["input"]["first_frame_image"], "https://img.example/x.png")
        self.assertEqual(build_tts_request("namaskar")["text"], "namaskar")

    def test_model_override_from_env(self):
        request = build_script_request(STORY, PLAN, env={"OPENAI_SCRIPT_MODEL": "gpt-x"})
        self.assertEqual(request["model"], "gpt-x")


class ResponseParsingTests(unittest.TestCase):
    def test_parse_script_response(self):
        data = {"choices": [{"message": {"content": json.dumps({
            "title": "Rain Station", "logline": "They meet again.",
            "dialogue": [{"scene": 1, "speaker": "Meera", "line": "Tu aalas?"}]})}}]}
        parsed = parse_script_response(data)
        self.assertEqual(parsed["title"], "Rain Station")
        self.assertEqual(parsed["dialogue"][0]["speaker"], "Meera")

    def test_parse_image_response_url_and_base64(self):
        self.assertEqual(parse_image_response({"data": [{"url": "https://i/x.png"}]}),
                         {"image_url": "https://i/x.png"})
        self.assertEqual(parse_image_response({"data": [{"b64_json": "AAAA"}]}),
                         {"image_base64": "AAAA"})
        with self.assertRaises(ValueError):
            parse_image_response({"data": [{}]})

    def test_parse_video_response(self):
        parsed = parse_video_response(
            {"id": "pred1", "status": "succeeded",
             "output": ["https://v/x.mp4"], "urls": {"get": "https://api/pred1"}})
        self.assertEqual(parsed["video_url"], "https://v/x.mp4")
        self.assertEqual(parsed["status"], "succeeded")


class MockedEndToEndTests(unittest.TestCase):
    def test_enhance_plan_with_mocked_providers(self):
        transport = fake_transport_factory({
            "chat/completions": json_response({"choices": [{"message": {"content": json.dumps({
                "title": "Pausat Bhet", "logline": "A rainy reunion.",
                "dialogue": [{"scene": 1, "speaker": "Meera", "line": "Aarav, tu?"}]})}}]}),
            "images/generations": json_response({"data": [{"url": "https://img.example/k.png"}]}),
            "api.replicate.com": json_response(
                {"id": "p1", "status": "succeeded", "output": "https://vid.example/k.mp4",
                 "urls": {"get": "https://api.replicate.com/v1/predictions/p1"}}),
            "elevenlabs.io": (200, {"Content-Type": "audio/mpeg"}, b"fake-mp3-bytes"),
        })
        result = enhance_plan(STORY, PLAN, env=FAKE_ENV, transport=transport)
        self.assertEqual(result["script"]["source"], "openai")
        self.assertEqual(result["script"]["title"], "Pausat Bhet")
        self.assertEqual(result["keyframe"]["image_url"], "https://img.example/k.png")
        self.assertEqual(result["video"]["source"], "replicate")
        self.assertEqual(result["video"]["video_url"], "https://vid.example/k.mp4")
        self.assertEqual(result["voiceover"]["source"], "elevenlabs")
        self.assertTrue(result["voiceover"]["audio_base64"])
        # Video request must carry the generated keyframe as first frame.
        video_call = [c for c in transport.calls if "replicate" in c["url"]][0]
        self.assertIn("https://img.example/k.png", video_call["body"].decode())
        # Keys go in headers only, never in request bodies.
        for call in transport.calls:
            self.assertNotIn("test-", call["body"].decode(errors="ignore"))


if __name__ == "__main__":
    unittest.main()
