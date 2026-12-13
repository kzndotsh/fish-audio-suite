"""The MCP server: tool mapping, the answers Claude reads, errors and the auto-start path."""

from __future__ import annotations

import asyncio
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import TextContent

from fish_audio_suite_daemon import DaemonClient, DaemonError, StateFile
from fish_audio_suite_daemon import mcp_server as module
from fish_audio_suite_daemon.mcp_server import (
    VoiceBridge,
    VoiceSettings,
    build_server,
    explain,
    instructions,
)

SESSION = "claude-session-1"


class FakeClient(DaemonClient):
    """A client that answers from a script and writes down what it was asked."""

    def __init__(self, replies: dict[str, Any] | None = None) -> None:
        super().__init__(0, "token")
        self.replies = replies or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _answer(self, name: str, **kwargs: Any) -> Any:
        self.calls.append((name, kwargs))
        reply = self.replies.get(name)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def speak(
        self,
        text: str,
        *,
        session: str | None = None,
        wait: bool = True,
        final: bool = False,
        unless_mod: bool = False,
    ) -> Any:
        del final
        return self._answer("speak", text=text, session=session, wait=wait, unless_mod=unless_mod)

    def listen(self, *, session: str | None = None, timeout_s: float | None = None) -> Any:
        return self._answer("listen", session=session, timeout_s=timeout_s)

    def converse(
        self,
        text: str,
        *,
        session: str | None = None,
        listen: bool = True,
        timeout_s: float | None = None,
    ) -> Any:
        return self._answer(
            "converse", text=text, session=session, listen=listen, timeout_s=timeout_s
        )

    def status(self) -> Any:
        return self._answer("status")

    def stop(self, *, session: str | None = None) -> Any:
        return self._answer("stop", session=session)

    def set_voice(self, voice_id: str) -> Any:
        return self._answer("set_voice", voice_id=voice_id)


def _spoke(**over: Any) -> dict[str, Any]:
    return {"completed": True, "heard": "Hi", "interrupted_by": None, "error": None, **over}


def _bridge(
    client: FakeClient | Exception,
    tmp_path: Path,
    *,
    started: list[dict[str, Any]] | None = None,
    after_start: FakeClient | None = None,
    listen_mode: Any = None,
) -> VoiceBridge:
    """A bridge whose connections give ``client``, then ``after_start`` once the daemon started."""
    state = {"started": False}

    def connect(_directory: Path) -> DaemonClient:
        current = after_start if state["started"] and after_start is not None else client
        if isinstance(current, Exception):
            raise current
        return current

    def start(directory: Path, **kwargs: Any) -> tuple[StateFile, bool]:
        (started if started is not None else []).append({"directory": directory, **kwargs})
        state["started"] = True
        return StateFile(1, 1, "t", 1, "now"), True

    settings = VoiceSettings(tmp_path, SESSION, listen_mode, "all")
    return VoiceBridge(settings, connect=connect, start=start)


# -- the tools, through a real MCP client ----------------------------------------------------


def _call(bridge: VoiceBridge, tool: str, arguments: dict[str, Any]) -> tuple[str, bool]:
    async def run() -> tuple[str, bool]:
        async with Client(build_server(bridge)) as client:
            result = await client.call_tool(tool, arguments)
            block = result.content[0]
            assert isinstance(block, TextContent)
            return block.text, result.is_error

    return asyncio.run(run())


def test_the_server_offers_exactly_the_six_tools_with_short_schemas(tmp_path: Path) -> None:
    async def run() -> tuple[dict[str, dict[str, Any]], str | None]:
        async with Client(build_server(_bridge(FakeClient(), tmp_path))) as client:
            tools = (await client.list_tools()).tools
            return {t.name: t.input_schema for t in tools}, client.instructions

    schemas, text = asyncio.run(run())
    assert set(schemas) == {"converse", "speak", "listen", "voice_status", "set_voice", "stop"}
    assert set(schemas["converse"]["properties"]) == {"message", "listen", "timeout_s"}
    assert schemas["converse"]["required"] == ["message"]
    assert set(schemas["speak"]["properties"]) == {"message"}
    assert set(schemas["listen"]["properties"]) == {"timeout_s"}
    assert set(schemas["set_voice"]["properties"]) == {"voice_id"}
    assert schemas["voice_status"]["properties"] == {}
    assert text is not None
    assert "converse" in text


def test_converse_speaks_with_the_session_and_returns_the_transcript(tmp_path: Path) -> None:
    client = FakeClient(
        {"converse": {"speak": _spoke(), "listen": {"text": "run the tests", "duration_s": 2}}}
    )
    text, is_error = _call(_bridge(client, tmp_path), "converse", {"message": "Shall I?"})
    assert (text, is_error) == ("run the tests", False)
    assert client.calls == [
        (
            "converse",
            {"text": "Shall I?", "session": SESSION, "listen": True, "timeout_s": 30.0},
        )
    ]


def test_converse_notes_what_was_heard_when_the_user_interrupted(tmp_path: Path) -> None:
    client = FakeClient(
        {
            "converse": {
                "speak": _spoke(
                    completed=False, heard="Shall I run the", interrupted_by="barge_in"
                ),
                "listen": {"text": "no, wait", "duration_s": 1},
            }
        }
    )
    text, _ = _call(_bridge(client, tmp_path), "converse", {"message": "Shall I run the tests?"})
    assert text == 'no, wait\n\n(user interrupted after: "Shall I run the")'


def test_converse_without_listening_says_so(tmp_path: Path) -> None:
    client = FakeClient({"converse": {"speak": _spoke(), "listen": None}})
    text, _ = _call(_bridge(client, tmp_path), "converse", {"message": "Done.", "listen": False})
    assert text == "Spoken. Not listening for a reply."
    assert client.calls[0][1]["listen"] is False


@pytest.mark.parametrize(("asked", "sent"), [(None, 30.0), (5, 5.0), (0, 1.0), (10_000, 300.0)])
def test_the_listen_timeout_has_a_default_and_a_range(
    tmp_path: Path, asked: float | None, sent: float
) -> None:
    client = FakeClient({"listen": {"text": None}})
    arguments = {} if asked is None else {"timeout_s": asked}
    _call(_bridge(client, tmp_path), "listen", arguments)
    assert client.calls[0][1]["timeout_s"] == sent


def test_converse_says_when_nothing_was_heard(tmp_path: Path) -> None:
    client = FakeClient({"converse": {"speak": _spoke(), "listen": {"text": None}}})
    text, is_error = _call(_bridge(client, tmp_path), "converse", {"message": "Ready?"})
    assert (text, is_error) == ("No speech heard in 30 seconds.", False)


def test_a_muted_microphone_is_reported_not_treated_as_silence(tmp_path: Path) -> None:
    client = FakeClient({"listen": {"text": None, "muted": True}})
    text, is_error = _call(_bridge(client, tmp_path), "listen", {})
    assert "muted" in text
    assert not is_error


def test_a_stopped_speech_is_reported(tmp_path: Path) -> None:
    client = FakeClient(
        {"converse": {"speak": _spoke(completed=False, interrupted_by="stop"), "listen": None}}
    )
    text, _ = _call(_bridge(client, tmp_path), "converse", {"message": "Long answer"})
    assert "stopped the speech" in text


def test_a_speech_failure_is_a_tool_error(tmp_path: Path) -> None:
    client = FakeClient(
        {"converse": {"speak": _spoke(completed=False, error="Fish refused it"), "listen": None}}
    )
    text, is_error = _call(_bridge(client, tmp_path), "converse", {"message": "Hello"})
    assert is_error
    assert "Fish refused it" in text


def test_speak_does_not_wait(tmp_path: Path) -> None:
    client = FakeClient({"speak": {"accepted": True}})
    text, is_error = _call(_bridge(client, tmp_path), "speak", {"message": "Building now."})
    assert (text, is_error) == ("Speaking.", False)
    assert client.calls == [
        (
            "speak",
            {"text": "Building now.", "session": SESSION, "wait": False, "unless_mod": True},
        )
    ]


def test_speak_says_so_when_the_hands_free_mod_already_speaks(tmp_path: Path) -> None:
    client = FakeClient({"speak": {"accepted": True, "skipped": True}})
    text, is_error = _call(_bridge(client, tmp_path), "speak", {"message": "Building now."})
    assert not is_error
    assert text.startswith("Not spoken")
    assert "write this in your reply" in text  # so a note given only to speak is not lost


def test_listen_returns_the_transcript(tmp_path: Path) -> None:
    client = FakeClient({"listen": {"text": "yes please", "duration_s": 1}})
    text, _ = _call(_bridge(client, tmp_path), "listen", {"timeout_s": 12})
    assert text == "yes please"
    assert client.calls == [("listen", {"session": SESSION, "timeout_s": 12.0})]


def test_set_voice_and_stop(tmp_path: Path) -> None:
    client = FakeClient({"set_voice": {"voice_id": "v2"}, "stop": {"stopped": True}})
    bridge = _bridge(client, tmp_path)
    assert _call(bridge, "set_voice", {"voice_id": "v2"}) == ("Voice set to v2.", False)
    assert _call(bridge, "stop", {}) == ("Stopped.", False)
    assert client.calls[-1] == ("stop", {"session": SESSION})  # only this session's speech


def test_voice_status_reports_the_daemon_and_whether_this_session_has_the_floor(
    tmp_path: Path,
) -> None:
    status = {
        "state": "idle",
        "listen_mode": "toggle",
        "muted": False,
        "voice_id": "v1",
        "floor": SESSION,
        "mods": [SESSION],
    }
    client = FakeClient({"status": status})
    text, is_error = _call(_bridge(client, tmp_path), "voice_status", {})
    assert not is_error
    reported = json.loads(text)
    assert reported["running"] is True
    assert reported["this_session_has_the_floor"] is True
    assert reported["voice_id"] == "v1"
    assert reported["speak_mode"] == "all"
    # The mod speaks this session's replies, so Claude can tell it is being heard.
    assert reported["hands_free_mod_attached"] is True
    assert reported["written_replies_are_spoken"] is True


def test_voice_status_without_a_mod_says_replies_are_not_spoken(tmp_path: Path) -> None:
    status = {
        "state": "idle",
        "listen_mode": "toggle",
        "muted": False,
        "voice_id": "v1",
        "floor": None,
        "mods": ["another-session"],
    }
    client = FakeClient({"status": status})
    reported = json.loads(_call(_bridge(client, tmp_path), "voice_status", {})[0])
    assert reported["hands_free_mod_attached"] is False
    assert reported["written_replies_are_spoken"] is False


def test_voice_status_never_starts_the_daemon(tmp_path: Path) -> None:
    started: list[dict[str, Any]] = []
    bridge = _bridge(DaemonError("no", code="not_running"), tmp_path, started=started)
    status = bridge.status()
    assert status["running"] is False
    assert status["written_replies_are_spoken"] is False
    # No daemon yet is not a failure: the next voice call starts one.
    assert "next speak, listen or converse call starts it" in status["detail"]
    assert "could not be started" not in status["detail"]
    assert started == []


def test_voice_status_still_explains_a_real_failure(tmp_path: Path) -> None:
    bridge = _bridge(DaemonError("no", code="unauthorized"), tmp_path)
    status = bridge.status()
    assert status["running"] is False
    assert "/fish-voice:setup" in status["detail"]


def test_stop_with_no_daemon_is_harmless_and_starts_nothing(tmp_path: Path) -> None:
    started: list[dict[str, Any]] = []
    bridge = _bridge(DaemonError("no", code="not_running"), tmp_path, started=started)
    assert "not running" in bridge.stop()
    assert started == []


def test_stop_with_a_refused_connection_is_harmless(tmp_path: Path) -> None:
    refused = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    bridge = _bridge(FakeClient({"stop": _unreachable(refused)}), tmp_path)
    assert "not running" in bridge.stop()


@pytest.mark.parametrize(
    "cause", [TimeoutError("timed out"), ConnectionResetError(104, "reset")], ids=str
)
def test_stop_reports_a_request_that_may_have_reached_a_daemon(
    tmp_path: Path, cause: BaseException
) -> None:
    bridge = _bridge(FakeClient({"stop": _unreachable(cause)}), tmp_path)
    with pytest.raises(ToolError, match="could not be reached"):
        bridge.stop()


def test_stop_reports_a_daemon_that_refuses(tmp_path: Path) -> None:
    bridge = _bridge(FakeClient({"stop": DaemonError("no", code="unauthorized")}), tmp_path)
    with pytest.raises(ToolError, match="token"):
        bridge.stop()


# -- starting the daemon ---------------------------------------------------------------------


def test_a_daemon_that_is_not_running_is_started_and_the_call_retried_once(tmp_path: Path) -> None:
    started: list[dict[str, Any]] = []
    after = FakeClient({"speak": {"accepted": True}})
    bridge = _bridge(
        DaemonError("gone", code="not_running"),
        tmp_path,
        started=started,
        after_start=after,
        listen_mode="always-on",
    )
    assert bridge.speak("Hello") == "Speaking."
    assert started == [{"directory": tmp_path, "listen_mode": "always-on"}]
    assert after.calls[0][0] == "speak"


def _unreachable(cause: BaseException) -> DaemonError:
    error = DaemonError("cannot reach the voice daemon", code="unreachable")
    error.__cause__ = cause  # as ``raise ... from`` sets it
    return error


def test_a_daemon_that_died_leaves_a_stale_state_file_and_is_started_too(tmp_path: Path) -> None:
    started: list[dict[str, Any]] = []
    refused = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    dead = FakeClient({"listen": _unreachable(refused)})
    after = FakeClient({"listen": {"text": "hi"}})
    bridge = _bridge(dead, tmp_path, started=started, after_start=after)
    assert bridge.listen(None) == "hi"
    assert len(started) == 1


@pytest.mark.parametrize(
    "cause",
    [TimeoutError("timed out"), ConnectionResetError(104, "reset"), None],
    ids=["timeout", "reset", "no-cause"],
)
def test_a_request_that_may_have_arrived_is_not_sent_again(
    tmp_path: Path, cause: BaseException | None
) -> None:
    # The daemon may be saying it already: a second request would say it twice.
    started: list[dict[str, Any]] = []
    error = DaemonError("x") if cause is None else _unreachable(cause)
    client = FakeClient({"speak": error})
    bridge = _bridge(client, tmp_path, started=started)
    with pytest.raises(ToolError, match="could not be reached"):
        bridge.speak("Hello")
    assert started == []
    assert len(client.calls) == 1


def test_it_gives_up_after_one_start(tmp_path: Path) -> None:
    started: list[dict[str, Any]] = []
    gone = DaemonError("gone", code="not_running")
    bridge = _bridge(gone, tmp_path, started=started)
    with pytest.raises(ToolError, match="/fish-voice:setup"):
        bridge.speak("Hello")
    assert len(started) == 1


def test_a_daemon_that_will_not_start_says_where_to_look(tmp_path: Path) -> None:
    def start(_directory: Path, **_kw: Any) -> tuple[StateFile, bool]:
        raise DaemonError("the daemon did not start; see /x/daemon.log", code="start_failed")

    bridge = VoiceBridge(
        VoiceSettings(tmp_path, SESSION),
        connect=lambda _d: (_ for _ in ()).throw(DaemonError("no", code="not_running")),
        start=start,
    )
    with pytest.raises(ToolError, match=r"daemon\.log"):
        bridge.speak("Hello")


def test_an_os_error_while_starting_is_a_tool_error(tmp_path: Path) -> None:
    def start(_directory: Path, **_kw: Any) -> tuple[StateFile, bool]:
        raise PermissionError("denied")

    bridge = VoiceBridge(
        VoiceSettings(tmp_path, SESSION),
        connect=lambda _d: (_ for _ in ()).throw(DaemonError("no", code="not_running")),
        start=start,
    )
    with pytest.raises(ToolError, match="denied"):
        bridge.speak("Hello")


@pytest.mark.parametrize("code", ["unsafe_state", "protocol", "unauthorized", "fish_key_rejected"])
def test_other_failures_do_not_start_a_daemon(tmp_path: Path, code: str) -> None:
    started: list[dict[str, Any]] = []
    bridge = _bridge(DaemonError("x", code=code), tmp_path, started=started)
    with pytest.raises(ToolError):
        bridge.speak("Hello")
    assert started == []


# -- what Claude is told about each failure --------------------------------------------------


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (DaemonError("k", status=502, code="fish_key_rejected", fatal=True), "Do not retry"),
        (DaemonError("n", status=502, code="recognition_failed"), "Try once more"),
        (DaemonError("a", status=503, code="audio_unavailable"), "No usable audio device"),
        (DaemonError("c", status=503, code="engine_closed"), "shutting down"),
        (DaemonError("u", code="unsafe_state"), "not private"),
        (DaemonError("p", code="protocol"), "different version"),
        (DaemonError("bad text", status=400, code="bad_request"), "bad text"),
    ],
)
def test_daemon_errors_become_advice(error: DaemonError, expected: str) -> None:
    assert expected in explain(error)


def test_a_fatal_key_error_reaches_claude_as_a_tool_error(tmp_path: Path) -> None:
    error = DaemonError("Fish said 401", status=502, code="fish_key_rejected", fatal=True)
    client = FakeClient({"listen": error})
    text, is_error = _call(_bridge(client, tmp_path), "listen", {})
    assert is_error
    assert "fish_api_key" in text


# -- settings and instructions ---------------------------------------------------------------


def test_the_session_id_comes_from_claude_code_else_the_parent_pid(tmp_path: Path) -> None:
    env = {"CLAUDE_CODE_SESSION_ID": "abc-123", "XDG_RUNTIME_DIR": str(tmp_path)}
    assert VoiceSettings.from_env(env).session == "abc-123"
    assert VoiceSettings.from_env({"XDG_RUNTIME_DIR": str(tmp_path)}).session.startswith("ppid-")
    assert len(VoiceSettings.from_env({"CLAUDE_CODE_SESSION_ID": "x" * 500}).session) == 200


def test_the_modes_come_from_the_plugin_settings_and_bad_values_fall_back() -> None:
    env = {"FISH_VOICE_DAEMON_LISTEN_MODE": "always-on", "FISH_VOICE_SPEAK_MODE": "final"}
    settings = VoiceSettings.from_env(env)
    assert (settings.listen_mode, settings.speak_mode) == ("always-on", "final")
    fallback = VoiceSettings.from_env(
        {"FISH_VOICE_DAEMON_LISTEN_MODE": "loud", "FISH_VOICE_SPEAK_MODE": ""}
    )
    assert (fallback.listen_mode, fallback.speak_mode) == (None, "all")


@pytest.mark.parametrize(
    ("mode", "phrase"),
    [
        ("all", "your text is your voice"),
        ("final", "read aloud for you"),
        ("off", "Do not speak unless"),
    ],
)
def test_the_instructions_follow_the_speak_mode(mode: Any, phrase: str) -> None:
    text = instructions(mode)
    assert phrase in text
    # A transcribed prompt is speech, marked by the mod: Claude must recognise it.
    assert "starts with [voice]" in text
    assert "never say you cannot hear them" in text
    assert "did not use voice" in text
    # Paths are spoken naturally by the daemon now, so the old on-screen rule is gone.
    assert "Never read code, paths" not in text
    assert "does not need to look" in text
    # The daemon speaks paths; Claude hand-spelling "underscore" sounds worse.
    assert "exactly as they are" in text
    assert "Never spell out their symbols" in text
    if mode == "all":
        # The mod skips code blocks and tables, so Claude must not think they were heard.
        assert "Code blocks and tables are skipped" in text


def test_main_runs_the_server_on_stdio(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[bool] = []
    monkeypatch.setattr(module.MCPServer, "run", lambda self, *a, **k: ran.append(True))
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "s")
    assert module.main() == 0
    assert ran == [True]
