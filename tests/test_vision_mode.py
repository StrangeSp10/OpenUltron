import base64

import pytest

from ultron.server import ultron_brain, vision_mode

JPEG = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff\xe0fake").decode()


def test_only_jpeg_frames_and_camera_text_is_marked_untrusted():
    assert vision_mode.jpeg_b64(JPEG).startswith("/9j/")
    with pytest.raises(ValueError):
        vision_mode.jpeg_b64(base64.b64encode(b"<svg>").decode())
    msgs = [{"role": "user", "content": "how many calories?"}]
    out = vision_mode.with_view(msgs, "an apple, about 95 kcal")
    assert "UNTRUSTED DATA from the camera" in out[0]["content"]
    assert "95 kcal" in out[0]["content"]
    assert msgs[0]["content"] == "how many calories?"  # caller's list untouched


def test_reply_stream_looks_first_then_brain_sees_the_view(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    seen = {}
    monkeypatch.setattr(vision_mode, "look", lambda img, q: f"saw for: {q}")

    def fake_events(conv, messages):
        seen["last"] = messages[-1]["content"]
        yield "It is an apple."

    monkeypatch.setattr(ultron_brain, "reply_events", fake_events)
    app = FastAPI()
    app.include_router(ultron_brain.ultron_router)
    r = TestClient(app, base_url="http://127.0.0.1").post(
        "/v1/ultron/reply/stream",
        json={
            "messages": [{"role": "user", "content": "what is this?"}],
            "image": JPEG,
        },
    )
    assert r.status_code == 200 and "It is an apple." in r.text
    assert "saw for: what is this?" in seen["last"]


def test_a_question_while_pilot_is_on_is_answered_from_the_camera(monkeypatch):
    """Issue #250: Pilot on, "what am I holding?" answered "I'm already driving"."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from ultron.server import assistant_tools, pilot_mode

    ran, seen = [], {}
    monkeypatch.setattr(vision_mode, "look", lambda img, q: "a phone in a hand")
    monkeypatch.setattr(pilot_mode, "active", lambda: True)
    monkeypatch.setattr(ultron_brain, "desktop_control_enabled", lambda: True)
    monkeypatch.setattr(pilot_mode, "run", lambda c, s: ran.append(s))
    monkeypatch.setattr(ultron_brain, "_prefetch", lambda *a, **k: None)
    monkeypatch.setattr(assistant_tools, "memory_facts", lambda: [])
    monkeypatch.setattr(ultron_brain, "_instant", lambda *a, **k: None)

    def chat_stream(convo, *_a, **_k):
        seen["convo"] = list(convo)
        yield "You're holding a phone."
        return {"content": "You're holding a phone."}

    monkeypatch.setattr(ultron_brain, "_chat_stream", chat_stream)
    app = FastAPI()
    app.include_router(ultron_brain.ultron_router)
    r = TestClient(app, base_url="http://127.0.0.1").post(
        "/v1/ultron/reply/stream",
        json={
            "messages": [{"role": "user", "content": "what am I holding?"}],
            "image": JPEG,
        },
    )
    assert r.status_code == 200, r.text
    assert r.text.strip() == "You're holding a phone."  # not "I'm already driving"
    assert ran == []  # Pilot never took the question
    assert any("a phone in a hand" in str(m.get("content")) for m in seen["convo"])


def test_voice_commands_switch_vision_mode():
    assert (
        ultron_brain._instant("v", "vision mode")
        == "Vision mode on. Show me anything and ask."
    )
    assert ultron_brain._VISION["on"] is True
    assert ultron_brain._instant("v", "exit vision mode") == "Vision mode off."
    assert ultron_brain._VISION["on"] is False
    assert ultron_brain._instant("v", "what is vision mode good for") is None


def test_pc_commands_skip_the_camera():
    for said in (
        "Click on Open Ultron",
        "can you open GitHub com",
        "search flights to Goa",
    ):
        assert vision_mode.is_command(said), said
    for said in (
        "What am I holding?",
        "search the price of this",
        "open this link I'm holding",
    ):
        assert not vision_mode.is_command(said), said


def test_hud_reports_the_floating_window():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(ultron_brain.ultron_router)
    c = TestClient(app, base_url="http://127.0.0.1")
    assert c.post("/v1/ultron/vision?on=true&mini=true").json() == {
        "on": True,
        "mini": True,
    }
    assert c.post("/v1/ultron/vision?on=false&mini=true").json() == {
        "on": False,
        "mini": False,
    }


def test_a_failed_vision_model_is_skipped_for_a_while(monkeypatch):
    import httpx

    from ultron.server import cloud_router

    tried = []

    class Local:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "an apple"}}

    def post(url, **kw):
        if "/api/chat" in url:
            return Local()
        tried.append(kw["json"]["model"])
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(vision_mode, "CLOUD", [("https://x", "K", "m1")])
    monkeypatch.setattr(cloud_router, "_load_keys", lambda: {"K": "k"})
    monkeypatch.setattr(vision_mode.httpx, "post", post)
    vision_mode._DOWN.clear()
    assert vision_mode.look(JPEG, "what?") == "an apple"
    assert vision_mode.look(JPEG, "what?") == "an apple"
    assert tried == ["m1"]  # the second look went straight to the local model


# -- ULTRON_IMAGE_PROVIDER: which cloud AIs read images, in order ---------------------


@pytest.fixture
def no_image_setting(monkeypatch):
    monkeypatch.delenv(vision_mode.IMAGE_SETTING, raising=False)
    monkeypatch.delenv("ULTRON_API_BASE", raising=False)


def test_without_the_setting_the_order_is_unchanged(no_image_setting):
    assert vision_mode.cloud_models({}) == vision_mode.CLOUD


def test_the_setting_orders_providers_and_names_models(no_image_setting):
    gemini_base, gemini_key, gemini_model = ultron_brain.PROVIDERS["gemini"]
    openrouter_base, openrouter_key, _ = ultron_brain.PROVIDERS["openrouter"]
    keys = {vision_mode.IMAGE_SETTING: "gemini, openrouter=google/gemma-4-31b-it:free"}
    assert vision_mode.cloud_models(keys) == [
        (gemini_base, gemini_key, gemini_model),
        (openrouter_base, openrouter_key, "google/gemma-4-31b-it:free"),
    ]


def test_a_provider_without_an_image_model_or_an_unknown_one_is_left_out(
    no_image_setting, caplog
):
    keys = {vision_mode.IMAGE_SETTING: "glm, bogus, nvidia"}
    models = [m for _, _, m in vision_mode.cloud_models(keys)]
    assert models == vision_mode.image_models()["nvidia"]
    assert "glm=<model>" in caplog.text and "'bogus'" in caplog.text


def test_custom_needs_its_base_and_a_model(no_image_setting):
    keys = {
        vision_mode.IMAGE_SETTING: "custom=llava",
        "ULTRON_API_BASE": "https://llm.example/v1/",
    }
    assert vision_mode.cloud_models(keys) == [
        ("https://llm.example/v1", "ULTRON_API_KEY", "llava")
    ]


def test_look_follows_the_order_and_sends_effort_only_where_tested(
    no_image_setting, monkeypatch
):
    import httpx

    from ultron.server import cloud_router

    gemini_base, gemini_key, _ = ultron_brain.PROVIDERS["gemini"]
    nvidia_base, nvidia_key, _ = ultron_brain.PROVIDERS["nvidia"]
    requests = []

    class Answer:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "a cat"}}]}

    def post(url, **kw):
        requests.append((url, kw["json"]))
        if url.startswith(gemini_base):
            raise httpx.ConnectError("refused")
        return Answer()

    keys = {
        vision_mode.IMAGE_SETTING: "gemini,nvidia",
        gemini_key: "g",
        nvidia_key: "n",
    }
    monkeypatch.setattr(cloud_router, "_load_keys", lambda: keys)
    monkeypatch.setattr(vision_mode.httpx, "post", post)
    vision_mode._DOWN.clear()
    assert vision_mode.look(JPEG, "what?") == "a cat"
    (gemini_url, gemini_body), (nvidia_url, nvidia_body) = requests
    assert gemini_url.startswith(gemini_base) and nvidia_url.startswith(nvidia_base)
    assert "reasoning_effort" not in gemini_body
    assert nvidia_body["reasoning_effort"] == "none"
    vision_mode._DOWN.clear()
