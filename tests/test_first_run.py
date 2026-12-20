"""First-time setup: the questions, skipping them, and the keys file they write."""

from __future__ import annotations

import runpy
import sys

import pytest

from ultron import first_run
from ultron.server.ultron_brain import PROVIDERS

# The real ones: the autouse fixture below replaces them with fakes in every test.
REAL_CHECK_KEY = first_run.check_key
REAL_OLLAMA_LIST = first_run.ollama_list


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [QWEN]}))
    monkeypatch.setattr(first_run, "check_key", lambda *a: True)
    return tmp_path


DEFAULT = "http://localhost:11434"
QWEN = first_run.LocalModel("qwen3.5:2b", 2.7, True)
CODER = first_run.LocalModel("qwen2.5-coder:7b", 4.7, False)
BIG_QWEN = first_run.LocalModel("qwen3.5:9b", 6.6, True)
# The two Ollama answers when it is found with qwen3.5:2b: use it, keep that model.
OLLAMA_OK = ("", "")
# With a cloud AI, the image AIs' order comes next: Enter keeps it.
IMAGE_ORDER_KEPT = ""
# Then, when one of those AIs has its key, the screen question: Enter means no.
NO_CLOUD_SCREEN = ""


def ollama(by_url):
    """A fake ollama_list: the models of each Ollama address that answers."""
    return lambda url=None: by_url.get(first_run.ollama_url(url))


def scripted(*answers):
    """An ask() that gives these answers in order, and records the questions."""
    asked, queue = [], list(answers)

    def ask(question):
        asked.append(question)
        if not queue:
            raise AssertionError(f"Unexpected question: {question}")
        answer = queue.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    ask.asked = asked
    return ask


def run(*answers, **kw):
    ask = scripted(*answers)
    return first_run.run(ask=ask, secret=ask, say=lambda s: None, **kw), ask


def test_every_choice_is_a_provider_the_brain_knows():
    for c in first_run.CHOICES:
        assert not c.provider or c.provider in PROVIDERS


def test_nvidia_setup():
    values, _ = run(
        "1",
        "nvapi-test-key-123456",
        "",
        *OLLAMA_OK,
        IMAGE_ORDER_KEPT,
        NO_CLOUD_SCREEN,
        "n",
        "",
    )
    assert values["ULTRON_PROVIDER"] == "nvidia"
    assert values["NVIDIA_API_KEY"] == "nvapi-test-key-123456"
    assert values["ULTRON_BRAIN_MODEL"] == ""  # empty = the provider's default


def test_ok_at_the_model_question_means_the_default(home):
    """Issue #302: "ok" after "[OK] The key works." was saved as the model name."""
    values, _ = run(
        "1",
        "nvapi-test-key-123456",
        "ok",
        *OLLAMA_OK,
        IMAGE_ORDER_KEPT,
        NO_CLOUD_SCREEN,
        "n",
        "",
    )
    assert values["ULTRON_BRAIN_MODEL"] == ""
    # A saved "ok" is not offered again: Enter now gives the default.
    first_run.write_keys({**values, "ULTRON_BRAIN_MODEL": "ok"})
    again, _ = run(
        "1",
        "",
        "",
        *OLLAMA_OK,
        IMAGE_ORDER_KEPT,
        NO_CLOUD_SCREEN,
        "n",
        "",
        first_time=False,
    )
    assert again["ULTRON_BRAIN_MODEL"] == ""


def test_skip_at_the_first_question():
    values, _ = run("s")
    assert values is None


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), EOFError()])
def test_ctrl_c_or_closed_input_skips(stop):
    values, _ = run("1", stop)
    assert values is None


def test_refused_key_can_be_typed_again(monkeypatch):
    results = iter([False, True])
    monkeypatch.setattr(first_run, "check_key", lambda *a: next(results))
    values, _ = run(
        "1",
        "bad-key-123456789",
        "y",
        "good-key-123456789",
        "",
        *OLLAMA_OK,
        IMAGE_ORDER_KEPT,
        NO_CLOUD_SCREEN,
        "n",
        "",
    )
    assert values["NVIDIA_API_KEY"] == "good-key-123456789"


def test_custom_provider_asks_for_its_address():
    values, _ = run(
        "8",
        "api.example.com",
        "https://api.example.com/v1",
        "sk-1",
        "m1",
        *OLLAMA_OK,
        IMAGE_ORDER_KEPT,
        "n",
        "",
    )
    assert values["ULTRON_PROVIDER"] == "custom"
    assert values["ULTRON_API_BASE"] == "https://api.example.com/v1"
    assert values["ULTRON_API_KEY"] == "sk-1"
    assert values["ULTRON_BRAIN_MODEL"] == "m1"


def test_local_only_clears_the_provider(home):
    first_run.write_keys({"ULTRON_PROVIDER": "nvidia", "NVIDIA_API_KEY": "k"})
    values, _ = run("10", *OLLAMA_OK, NO_CLOUD_SCREEN, "n", "", first_time=False)
    assert values["ULTRON_PROVIDER"] == ""
    assert values["NVIDIA_API_KEY"] == "k"  # kept for later


def test_rerun_keeps_current_values_on_enter(home):
    first_run.write_keys({"ULTRON_PROVIDER": "gemini", "GEMINI_API_KEY": "g" * 20})
    values, ask = run(
        "", "", "", *OLLAMA_OK, IMAGE_ORDER_KEPT, "n", "", first_time=False
    )
    assert values["ULTRON_PROVIDER"] == "gemini"
    assert values["GEMINI_API_KEY"] == "g" * 20
    assert any("Enter keeps ...gggg" in q for q in ask.asked)


def test_extras():
    values, _ = run(
        "1",
        "",
        "",
        *OLLAMA_OK,
        IMAGE_ORDER_KEPT,
        "y",
        "Asha",
        "Pune",
        "",
        "",
        "",
        "",
        "",
    )
    assert values["ULTRON_CREATOR"] == "Asha"
    assert values["ULTRON_HOME_CITY"] == "Pune"


def test_declining_to_save():
    values, _ = run("1", "", "", *OLLAMA_OK, IMAGE_ORDER_KEPT, "n", "n")
    assert values is None


def test_file_has_every_setting_and_keeps_unknown_ones(home):
    path = first_run.write_keys({"NVIDIA_API_KEY": "abc", "MY_OWN": "x=1"})
    text = path.read_text(encoding="utf-8")
    for _, key_name, _ in PROVIDERS.values():
        assert f"\n{key_name}=" in text
    assert "\nULTRON_PROVIDER=\n" in text
    values = first_run.read_keys(path)
    assert values.pop("NVIDIA_API_KEY") == "abc"
    assert values.pop("MY_OWN") == "x=1"
    assert not any(values.values())  # everything else is there, empty


def test_first_start_without_a_console_makes_an_empty_file(home):
    path = first_run.ensure(interactive=False, say=lambda s: None)
    assert path.exists()
    assert not any(first_run.read_keys(path).values())


def test_existing_file_is_left_alone(home):
    path = first_run.write_keys({"NVIDIA_API_KEY": "keep"})
    first_run.ensure(interactive=False, say=lambda s: None)
    assert first_run.read_keys(path)["NVIDIA_API_KEY"] == "keep"


def test_mask_never_shows_a_short_secret():
    assert first_run.mask("") == "(not set)"
    assert first_run.mask("short") == "********"
    assert first_run.mask("fifteen-letters") == "********"


def test_mask_shows_at_most_the_last_4_characters_of_a_key():
    assert first_run.mask("nvapi-abcdefghijklmnop") == "...mnop"


def test_mask_shows_nothing_of_a_password():
    gmail_app_password = "abcdefghijklmnop"  # 16 letters, like Google's
    assert first_run.mask(gmail_app_password, is_password=True) == "********"


@pytest.mark.parametrize(
    ("name", "is_password"),
    [
        ("GMAIL_APP_PASSWORD", True),
        ("TELEGRAM_BOT_TOKEN", True),
        ("GOOGLE_CALENDAR_ICS", True),
        ("NVIDIA_API_KEY", False),
    ],
)
def test_which_settings_are_passwords(name, is_password):
    assert first_run.is_password_setting(name) is is_password


def test_saved_passwords_never_show_in_the_setup_window(home):
    """Neither in the questions nor in the summary: people share screenshots."""
    gmail_app_password = "abcdefghijklmnop"
    telegram_token = "123456789:AAbbCCddEEffGGhhIIjj"
    first_run.write_keys(
        {
            "ULTRON_PROVIDER": "nvidia",
            "NVIDIA_API_KEY": "nvapi-0000000000009876",
            "GMAIL_APP_PASSWORD": gmail_app_password,
            "TELEGRAM_BOT_TOKEN": telegram_token,
        }
    )
    shown_lines = []
    ask = scripted(
        "", "", "", *OLLAMA_OK, IMAGE_ORDER_KEPT, "y", "", "", "", "", "", "", ""
    )
    first_run.run(ask=ask, secret=ask, say=shown_lines.append, first_time=False)
    screen = "\n".join(ask.asked + shown_lines)
    for secret_part in ("abcd", "mnop", "AAbb", "IIjj", "123456789", "nvapi"):
        assert secret_part not in screen
    assert "NVIDIA_API_KEY = ...9876" in screen  # a key: only its last 4


# -- local AI (Ollama) --------------------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "url"),
    [
        ("", "http://localhost:11434"),
        ("localhost", "http://localhost:11434"),
        (":11435", "http://localhost:11435"),
        ("192.168.1.20", "http://192.168.1.20:11434"),
        ("0.0.0.0:11434", "http://localhost:11434"),  # Ollama's own bind form
        ("http://127.0.0.1:11434/", "http://127.0.0.1:11434"),
        ("https://ollama.example.com:443", "https://ollama.example.com:443"),
    ],
)
def test_ollama_addresses_people_type(typed, url):
    assert first_run.ollama_url(typed) == url


@pytest.mark.parametrize(
    ("env", "url"),
    [
        ("", "http://localhost:11434"),
        ("0.0.0.0", "http://localhost:11434"),
        ("http://0.0.0.0:11434", "http://localhost:11434"),
        ("127.0.0.1:11435", "http://127.0.0.1:11435"),
        # Full addresses are left alone: no port added, no path lost.
        ("https://ollama.example.com/", "https://ollama.example.com"),
        ("http://box/ollama", "http://box/ollama"),
    ],
)
def test_ollama_host_accepts_ollamas_own_short_form(monkeypatch, env, url):
    """'0.0.0.0' made every local answer 'Sorry, something went wrong there' (#221)."""
    monkeypatch.setenv("OLLAMA_HOST", env)
    assert first_run.ollama_host() == url


def test_ollama_host_resolves_an_explicit_value(monkeypatch):
    """An explicit host (config.toml / cloud-keys.env) gets short-form handling."""
    monkeypatch.setenv("OLLAMA_HOST", "http://10.0.0.9:11434")
    assert first_run.ollama_host("0.0.0.0") == "http://localhost:11434"
    assert first_run.ollama_host("127.0.0.1:11435") == "http://127.0.0.1:11435"
    assert (
        first_run.ollama_host("https://ollama.example.com/v1")
        == "https://ollama.example.com/v1"
    )
    assert first_run.ollama_host() == "http://10.0.0.9:11434"


def test_found_ollama_is_saved_with_its_model():
    values, _ = run("10", *OLLAMA_OK, "n", "")
    assert values["OLLAMA_HOST"] == DEFAULT
    assert values["OMNIROUTE_LOCAL_FALLBACK"] == "qwen3.5:2b"
    assert values["ULTRON_VISION_MODEL"] == "qwen3.5:2b"  # it reads images too


def test_existing_model_without_vision_gets_a_screen_reader(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [CODER]}))
    pulled = []
    monkeypatch.setattr(
        first_run, "pull", lambda url, name, say: pulled.append((url, name)) or True
    )
    # use this Ollama, model 1 (coder), screen reader: d (download), yes download
    values, ask = run("10", "", "1", "d", "", "n", "")
    assert values["OMNIROUTE_LOCAL_FALLBACK"] == "qwen2.5-coder:7b"
    assert values["ULTRON_VISION_MODEL"] == "qwen3.5:2b"
    assert pulled == [(DEFAULT, "qwen3.5:2b")]


def test_ollama_on_another_port(monkeypatch):
    other = "http://localhost:11435"
    monkeypatch.setattr(first_run, "ollama_list", ollama({other: [QWEN]}))
    values, _ = run("10", ":11435", "", "n", "")
    assert values["OLLAMA_HOST"] == other
    assert values["OMNIROUTE_LOCAL_FALLBACK"] == "qwen3.5:2b"


def test_ollama_on_another_pc_by_choice(monkeypatch):
    """Ollama answers here, but the user points Ultron at another one."""
    lan = "http://192.168.1.20:11434"
    found = ollama({DEFAULT: [QWEN], lan: [CODER, QWEN]})
    monkeypatch.setattr(first_run, "ollama_list", found)
    values, _ = run("10", "n", "192.168.1.20", "1", "", "n", "")
    assert values["OLLAMA_HOST"] == lan
    assert values["OMNIROUTE_LOCAL_FALLBACK"] == "qwen2.5-coder:7b"
    assert values["ULTRON_VISION_MODEL"] == "qwen3.5:2b"  # the vision one, by default


def test_no_ollama_can_be_skipped(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({}))
    values, _ = run("10", "", "n", "")
    assert not values.get("OLLAMA_HOST")


def test_unreachable_address_can_be_saved_for_later(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({}))
    values, _ = run("10", "10.0.0.5", "n", "y", "n", "")
    assert values["OLLAMA_HOST"] == "http://10.0.0.5:11434"


def test_no_screen_reader_is_allowed(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [CODER]}))
    values, _ = run("10", "", "1", "-", "n", "")
    assert values["ULTRON_VISION_MODEL"] == ""


class FakeStream:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return iter(self.lines)


def test_pull_shows_progress_and_finishes(monkeypatch):
    lines = [
        '{"status": "pulling manifest"}',
        '{"status": "pulling abc", "total": 100, "completed": 5}',
        '{"status": "pulling abc", "total": 100, "completed": 7}',
        '{"status": "pulling abc", "total": 100, "completed": 55}',
        '{"status": "success"}',
    ]
    monkeypatch.setattr(first_run.httpx, "stream", lambda *a, **k: FakeStream(lines))
    said = []
    assert first_run.pull(DEFAULT, "qwen3.5:2b", said.append) is True
    assert said == [
        "  pulling manifest",
        "  pulling abc 5%",
        "  pulling abc 55%",
        "  success",
    ]


def test_pull_reports_ollamas_error(monkeypatch):
    lines = ['{"error": "pull model manifest: file does not exist"}']
    monkeypatch.setattr(first_run.httpx, "stream", lambda *a, **k: FakeStream(lines))
    said = []
    assert first_run.pull(DEFAULT, "nope", said.append) is False
    assert "file does not exist" in said[-1]


# -- the keys file, key checks and Ollama's answers ---------------------------------


def test_quoted_values_are_read_without_their_quotes(home):
    path = home / "keys.env"
    path.write_text('A="x y"\nB=\'z\'\nC="\n', encoding="utf-8")
    assert first_run.read_keys(path) == {"A": "x y", "B": "z", "C": '"'}


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code, self.payload, self.text = status_code, payload, text

    @property
    def is_success(self):
        return 200 <= self.status_code < 300

    def raise_for_status(self):
        if not self.is_success:
            raise first_run.httpx.HTTPStatusError("bad", request=None, response=None)

    def json(self):
        return self.payload


@pytest.mark.parametrize(
    ("status_code", "verdict"), [(200, True), (401, False), (403, False), (404, None)]
)
def test_check_key_reads_the_providers_answer(monkeypatch, status_code, verdict):
    monkeypatch.setattr(
        first_run.httpx, "get", lambda url, **kw: FakeResponse(status_code)
    )
    assert REAL_CHECK_KEY("https://api.example.com/v1/", "k") is verdict


@pytest.mark.parametrize(("chat", "verdict"), [(403, False), (401, False), (400, True)])
def test_a_models_list_open_to_anyone_does_not_prove_the_key(
    monkeypatch, chat, verdict
):
    """Issue #309: NVIDIA lists its models for any key, so a bad one looked good."""
    asked = []

    def post(url, **kw):
        asked.append((url, kw["json"]))
        return FakeResponse(chat)

    monkeypatch.setattr(first_run.httpx, "get", lambda url, **kw: FakeResponse(200))
    monkeypatch.setattr(first_run.httpx, "post", post)
    assert REAL_CHECK_KEY("https://api.example.com/v1/", "k", "m") is verdict
    assert asked == [("https://api.example.com/v1/chat/completions", {"model": "m"})]


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        ('{"error": {"message": "Please pass a valid API key"}}', False),
        ('{"error": {"message": "API key expired. Please renew it."}}', False),
        ('{"error": {"message": "User location is not supported"}}', None),
    ],
)
def test_google_refuses_a_wrong_key_with_a_400(monkeypatch, text, verdict):
    """Issue #355: setup couldn't tell, and saved the wrong key."""
    monkeypatch.setattr(
        first_run.httpx, "get", lambda url, **kw: FakeResponse(400, text=text)
    )
    assert REAL_CHECK_KEY("https://api.example.com/v1", "k", "m") is verdict


def test_setup_checks_the_key_with_the_providers_model(monkeypatch):
    seen = []
    monkeypatch.setattr(first_run, "check_key", lambda *a: seen.append(a) or True)
    run(
        "1",
        "nvapi-test-key-123456",
        "",
        *OLLAMA_OK,
        IMAGE_ORDER_KEPT,
        NO_CLOUD_SCREEN,
        "n",
        "",
    )
    base, _, model = PROVIDERS["nvidia"]
    assert seen == [(base, "nvapi-test-key-123456", model)]


def test_check_key_offline_cant_tell(monkeypatch):
    def offline(url, **kw):
        raise first_run.httpx.ConnectError("offline")

    monkeypatch.setattr(first_run.httpx, "get", offline)
    assert REAL_CHECK_KEY("https://api.example.com/v1", "k") is None


@pytest.mark.parametrize(
    ("typed", "url"),
    [
        ("[::1]:11434", "http://[::1]:11434"),
        ("localhost:port", "http://localhost:11434"),
    ],
)
def test_ollama_ipv6_and_bad_port_addresses(typed, url):
    assert first_run.ollama_url(typed) == url


def test_ollama_list_reads_names_sizes_and_vision(monkeypatch):
    tags = {
        "models": [
            {"name": "qwen3.5:2b", "size": 2_700_000_000, "capabilities": ["vision"]},
            {"name": "old:7b", "size": None},  # an Ollama that doesn't say
        ]
    }
    monkeypatch.setattr(
        first_run.httpx, "get", lambda url, **kw: FakeResponse(200, tags)
    )
    assert REAL_OLLAMA_LIST(DEFAULT) == [
        first_run.LocalModel("qwen3.5:2b", 2.7, True),
        first_run.LocalModel("old:7b", 0.0, None),
    ]


def test_ollama_list_is_none_when_nothing_answers(monkeypatch):
    monkeypatch.setattr(first_run.httpx, "get", lambda url, **kw: FakeResponse(500))
    assert REAL_OLLAMA_LIST(DEFAULT) is None


def test_ollama_models_are_the_names(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [QWEN, CODER]}))
    assert first_run.ollama_models(DEFAULT) == ["qwen3.5:2b", "qwen2.5-coder:7b"]
    assert first_run.ollama_models("http://10.0.0.9:11434") is None


def test_pull_skips_blank_lines_and_reports_a_failed_download(monkeypatch):
    monkeypatch.setattr(
        first_run.httpx, "stream", lambda *a, **k: FakeStream(["", "not json"])
    )
    said = []
    assert first_run.pull(DEFAULT, "qwen3.5:2b", said.append) is False
    assert said[-1].startswith("  [X] The download failed:")


def test_omniroute_installed_by_npm_or_on_path(home, monkeypatch):
    (home / "npm").mkdir()
    (home / "npm" / "omniroute.cmd").write_text("")
    monkeypatch.setenv("APPDATA", str(home))
    assert first_run.omniroute_installed() is True
    monkeypatch.setenv("APPDATA", str(home / "elsewhere"))
    monkeypatch.setattr(first_run.shutil, "which", lambda name: None)
    assert first_run.omniroute_installed() is False


# -- the questions' other answers ----------------------------------------------------


def test_a_dash_clears_a_saved_value(home):
    first_run.write_keys({"ULTRON_PROVIDER": "gemini", "GEMINI_API_KEY": "g" * 20})
    values, _ = run(
        "", "-", "", *OLLAMA_OK, IMAGE_ORDER_KEPT, "n", "", first_time=False
    )
    assert values["GEMINI_API_KEY"] == ""


def test_a_number_out_of_range_is_asked_again():
    values, ask = run("99", "1", "", "", *OLLAMA_OK, IMAGE_ORDER_KEPT, "n", "")
    assert values["ULTRON_PROVIDER"] == "nvidia"
    assert sum(q.startswith("Choose 1-10") for q in ask.asked) == 2


def test_a_key_that_cant_be_checked_is_saved_anyway(monkeypatch):
    monkeypatch.setattr(first_run, "check_key", lambda *a: None)
    values, _ = run(
        "1",
        "nvapi-unchecked-key",
        "",
        *OLLAMA_OK,
        IMAGE_ORDER_KEPT,
        NO_CLOUD_SCREEN,
        "n",
        "",
    )
    assert values["NVIDIA_API_KEY"] == "nvapi-unchecked-key"


def test_a_refused_key_is_kept_when_not_typed_again(monkeypatch):
    monkeypatch.setattr(first_run, "check_key", lambda *a: False)
    values, _ = run(
        "1",
        "refused-key-12345",
        "n",
        "",
        *OLLAMA_OK,
        IMAGE_ORDER_KEPT,
        NO_CLOUD_SCREEN,
        "n",
        "",
    )
    assert values["NVIDIA_API_KEY"] == "refused-key-12345"


@pytest.mark.parametrize("is_installed", [True, False])
def test_omniroute_choice_writes_its_model_once(home, monkeypatch, is_installed):
    monkeypatch.setattr(first_run, "omniroute_installed", lambda: is_installed)
    values, _ = run("9", *OLLAMA_OK, IMAGE_ORDER_KEPT, "n", "")
    assert values["ULTRON_PROVIDER"] == ""
    config = first_run.config_file()
    assert 'default_model = "ultron-free"' in config.read_text(encoding="utf-8")
    config.write_text("# the user's own\n", encoding="utf-8")
    run("9", *OLLAMA_OK, IMAGE_ORDER_KEPT, "n", "")
    assert config.read_text(encoding="utf-8") == "# the user's own\n"  # kept


def test_unreachable_address_can_be_left_out(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({}))
    values, _ = run("10", "10.0.0.5", "n", "n", "n", "")
    assert not values.get("OLLAMA_HOST")


def test_model_picker_asks_again_after_a_wrong_answer(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [QWEN, CODER]}))
    values, ask = run("10", "", "7", "two words", "qwen2.5-coder:7b", "-", "n", "")
    assert values["OMNIROUTE_LOCAL_FALLBACK"] == "qwen2.5-coder:7b"
    assert sum(q.startswith("Choose [") for q in ask.asked) == 4


def test_failed_download_lets_the_user_pick_again(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [CODER]}))
    monkeypatch.setattr(first_run, "pull", lambda url, name, say: False)
    # use this Ollama, type a new model, yes download (fails), then model 1, no reader
    values, _ = run("10", "", "llama4:8b", "y", "1", "-", "n", "")
    assert values["OMNIROUTE_LOCAL_FALLBACK"] == "qwen2.5-coder:7b"


def test_a_model_not_downloaded_now_is_saved_by_name(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [CODER]}))
    values, _ = run("10", "", "llama4:8b", "n", "-", "n", "")
    assert values["OMNIROUTE_LOCAL_FALLBACK"] == "llama4:8b"


def test_ctrl_c_at_the_save_question_saves_nothing():
    values, _ = run("1", "", "", *OLLAMA_OK, IMAGE_ORDER_KEPT, "n", KeyboardInterrupt())
    assert values is None


def test_setup_answers_are_saved(home, monkeypatch):
    monkeypatch.setattr(
        first_run, "run", lambda say, first_time: {"ULTRON_PROVIDER": "gemini"}
    )
    said = []
    path = first_run.ensure(interactive=True, say=said.append)
    assert first_run.read_keys(path)["ULTRON_PROVIDER"] == "gemini"
    assert said == [f"[OK] Saved {path}"]


@pytest.mark.parametrize(
    ("platform", "hint"),
    [
        ("win32", "Start Ultron.cmd --setup"),
        ("linux", "uv run python -m ultron.launcher --setup --no-start"),
    ],
)
def test_setup_hint_fits_the_system(monkeypatch, platform, hint):
    # Linux users were told to run a Windows file (#384).
    monkeypatch.setattr(sys, "platform", platform)
    assert runpy.run_path(first_run.__file__)["SETUP_HINT"] == hint


# -- the image AIs' order --------------------------------------------------------


def test_image_order_is_asked_with_a_cloud_ai_and_kept_on_enter():
    values, ask = run(
        "1", "nvapi-test-key-123456", "", *OLLAMA_OK, "", NO_CLOUD_SCREEN, "n", ""
    )
    assert any("Image AIs" in question for question in ask.asked)
    assert values.get(first_run.IMAGE_PROVIDER, "") == ""  # empty = the default order


def test_local_only_is_not_asked_about_image_ais():
    values, ask = run("10", *OLLAMA_OK, "n", "")
    assert not any("Image AIs" in question for question in ask.asked)


def test_a_new_image_order_is_saved_and_a_missing_key_asked():
    from ultron.server.vision_mode import image_models

    names = list(image_models())
    picked = f"{names.index('gemini') + 1},{names.index('nvidia') + 1}"
    values, _ = run(
        "1",
        "nvapi-test-key-123456",
        "",
        *OLLAMA_OK,
        picked,
        "gem-key-1234567",
        NO_CLOUD_SCREEN,
        "n",
        "",
    )
    assert values[first_run.IMAGE_PROVIDER] == "gemini,nvidia"
    assert values["GEMINI_API_KEY"] == "gem-key-1234567"


def test_a_kept_image_provider_keeps_its_own_model(home):
    first_run.write_keys(
        {
            "ULTRON_PROVIDER": "nvidia",
            "NVIDIA_API_KEY": "nvapi-0000000000001234",
            first_run.IMAGE_PROVIDER: "openrouter=google/gemma-4-31b-it:free,nvidia",
        }
    )
    from ultron.server.vision_mode import image_models

    names = list(image_models())
    reordered = f"{names.index('nvidia') + 1},{names.index('openrouter') + 1}"
    values, _ = run(
        "", "", "", *OLLAMA_OK, reordered, NO_CLOUD_SCREEN, "n", "", first_time=False
    )
    assert values[first_run.IMAGE_PROVIDER] == (
        "nvidia,openrouter=google/gemma-4-31b-it:free"
    )


def test_the_keys_file_lists_the_image_setting():
    assert f"{first_run.IMAGE_PROVIDER}=" in first_run.render({})


def screen_question(ask):
    """The screen-to-the-cloud questions the setup asked."""
    return [q for q in ask.asked if "screenshots to the cloud" in q]


def test_cloud_screen_reading_is_off_unless_the_user_says_yes():
    values, ask = run(
        "1", "nvapi-test-key-123456", "", *OLLAMA_OK, IMAGE_ORDER_KEPT, "", "n", ""
    )
    assert screen_question(ask) and screen_question(ask)[0].endswith("[y/N]: ")
    assert values["ULTRON_SCREEN_CLOUD"] == "0"  # a no is kept: not asked at each start


def test_yes_allows_cloud_screen_reading():
    values, _ = run(
        "1", "nvapi-test-key-123456", "", *OLLAMA_OK, IMAGE_ORDER_KEPT, "y", "n", ""
    )
    assert values["ULTRON_SCREEN_CLOUD"] == "1"


def test_asked_even_with_no_local_reader(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({}))
    # no Ollama: skip its address; then yes to the cloud
    values, ask = run(
        "1", "nvapi-test-key-123456", "", "", IMAGE_ORDER_KEPT, "y", "n", ""
    )
    assert screen_question(ask)
    assert values["ULTRON_SCREEN_CLOUD"] == "1"


def test_not_asked_without_a_vision_key():
    values, ask = run("10", *OLLAMA_OK, "n", "")
    assert not screen_question(ask)
    assert not values.get("ULTRON_SCREEN_CLOUD")


def test_rerun_offers_the_current_answer_and_can_take_it_back(home):
    first_run.write_keys(
        {
            "ULTRON_PROVIDER": "nvidia",
            "NVIDIA_API_KEY": "n" * 20,
            "ULTRON_SCREEN_CLOUD": "1",
        }
    )
    values, ask = run(
        "", "", "", *OLLAMA_OK, IMAGE_ORDER_KEPT, "n", "n", "", first_time=False
    )
    assert screen_question(ask)[0].endswith("[Y/n]: ")  # the current yes is the default
    assert values["ULTRON_SCREEN_CLOUD"] == "0"


def test_the_setting_is_in_the_file_with_its_explanation(home):
    text = first_run.write_keys({"ULTRON_SCREEN_CLOUD": "1"}).read_text("utf-8")
    assert "\nULTRON_SCREEN_CLOUD=1\n" in text
    assert "never while" in text and "password" in text


NVIDIA = {"ULTRON_PROVIDER": "nvidia", "NVIDIA_API_KEY": "n" * 20}


def review(keys, *answers):
    """Run the start-up review with scripted answers."""
    ask = scripted(*answers)
    return first_run.review(ask, lambda s: None, keys), ask


def test_review_asks_nothing_when_all_is_well(home):
    keys = {**NVIDIA, "OMNIROUTE_LOCAL_FALLBACK": "qwen3.5:2b"}
    assert review(keys)[0] is None  # no question asked (it would fail)
    assert not first_run.keys_file().exists()  # nothing saved


def test_review_offers_an_installed_model_for_a_missing_one(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [CODER, BIG_QWEN]}))
    values, ask = review({**NVIDIA, "ULTRON_SCREEN_CLOUD": "0"}, "", "")
    assert values["OMNIROUTE_LOCAL_FALLBACK"] == "qwen2.5-coder:7b"
    assert values["ULTRON_VISION_MODEL"] == "qwen3.5:9b"  # one that reads images
    assert first_run.read_keys()["ULTRON_VISION_MODEL"] == "qwen3.5:9b"  # saved


def test_review_saves_nothing_on_no(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [CODER, BIG_QWEN]}))
    values, _ = review({**NVIDIA, "ULTRON_SCREEN_CLOUD": "0"}, "n", "n")
    assert values is None
    assert not first_run.keys_file().exists()


def test_review_asks_consent_once_when_nothing_reads_the_screen(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({}))  # no Ollama
    values, ask = review(dict(NVIDIA), "")
    assert screen_question(ask)[0].endswith("[y/N]: ")
    assert values["ULTRON_SCREEN_CLOUD"] == "0"
    # answered: the next start asks nothing
    assert review(values)[0] is None


def test_review_does_not_ask_again_after_a_yes_or_without_a_key(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({}))
    assert review({**NVIDIA, "ULTRON_SCREEN_CLOUD": "1"})[0] is None
    assert review({"ULTRON_PROVIDER": "gemini", "GEMINI_API_KEY": "g" * 20})[0] is None


def test_review_asks_consent_when_the_reader_cant_read_images(monkeypatch):
    monkeypatch.setattr(first_run, "ollama_list", ollama({DEFAULT: [CODER]}))
    keys = {**NVIDIA, "OMNIROUTE_LOCAL_FALLBACK": "qwen2.5-coder:7b"}
    keys["ULTRON_VISION_MODEL"] = "qwen2.5-coder:7b"
    values, ask = review(keys, "y")
    assert screen_question(ask)
    assert values["ULTRON_SCREEN_CLOUD"] == "1"
