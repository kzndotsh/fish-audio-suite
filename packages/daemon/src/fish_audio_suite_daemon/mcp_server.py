"""The MCP server for Claude Code: a few voice tools that forward to the daemon.

Run it with ``fish-voice-mcp`` (needs the ``mcp`` extra). It speaks MCP over stdio, so nothing
here may print to stdout. Every tool call names this Claude Code session to the daemon, which
is how the floor knows whom the user is talking to. When the daemon is not running the first
call starts it, with the environment this server was given (the Fish key and voice), and tries
once more.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from fish_audio_suite_daemon.client import DaemonClient, DaemonError
from fish_audio_suite_daemon.config import state_dir
from fish_audio_suite_daemon.launch import start_background
from fish_audio_suite_daemon.protocol import LISTEN_MODES, ListenMode
from fish_audio_suite_daemon.state import StateFile

__all__ = ["SPEAK_MODES", "VoiceBridge", "VoiceSettings", "build_server", "main"]

type SpeakMode = Literal["all", "final", "off"]
type Connect = Callable[[Path], DaemonClient]
type Start = Callable[..., tuple[StateFile, bool]]

SPEAK_MODES: Final[tuple[SpeakMode, ...]] = ("all", "final", "off")
"""What the plugin's ``speak_mode`` setting may be. ``all``: narrate; ``final``: a hook reads
the last answer aloud; ``off``: speak only when asked."""

SESSION_ENV: Final = "CLAUDE_CODE_SESSION_ID"
"""Set by Claude Code for its stdio MCP servers."""
LISTEN_MODE_ENV: Final = "FISH_VOICE_DAEMON_LISTEN_MODE"
SPEAK_MODE_ENV: Final = "FISH_VOICE_SPEAK_MODE"
DEFAULT_LISTEN_S: Final = 30.0
"""How long ``converse`` and ``listen`` wait for the user to start speaking, unless told."""
MAX_LISTEN_S: Final = 300.0

_SETUP: Final = "Ask the user to run /fish-voice:setup, and carry on in text meanwhile."
_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VoiceSettings:
    """What the server needs to know about its surroundings.

    Attributes
    ----------
    directory : Path
        The daemon's state folder.
    session : str
        The id this Claude Code session goes by with the daemon.
    listen_mode : {"toggle", "always-on"} or None
        The mode to start the daemon in. None leaves it to ``daemon.toml``.
    speak_mode : {"all", "final", "off"}
        The plugin's ``speak_mode``, which shapes the instructions Claude is given.
    """

    directory: Path
    session: str
    listen_mode: ListenMode | None = None
    speak_mode: SpeakMode = "all"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> VoiceSettings:
        """Read the settings Claude Code hands this server.

        Parameters
        ----------
        env : Mapping or None, optional
            The environment. The process environment when None.

        Returns
        -------
        VoiceSettings
            The session is ``CLAUDE_CODE_SESSION_ID``, else ``ppid-<parent pid>``: the parent
            is Claude Code, which is one session per process. A mode that is missing or not
            one of the known values is left at its default.
        """
        env = os.environ if env is None else env
        session = env.get(SESSION_ENV, "").strip() or f"ppid-{os.getppid()}"
        listen: ListenMode | None = None
        for mode in LISTEN_MODES:
            if mode == env.get(LISTEN_MODE_ENV, "").strip():
                listen = mode
        speak: SpeakMode = "all"
        for choice in SPEAK_MODES:
            if choice == env.get(SPEAK_MODE_ENV, "").strip():
                speak = choice
        return cls(state_dir(env), session[:200], listen, speak)


def explain(e: DaemonError) -> str:
    """Say what a failed request means for Claude, and what to do about it.

    Parameters
    ----------
    e : DaemonError
        What the client raised.

    Returns
    -------
    str
        A sentence or two for the tool error.
    """
    messages = {
        "fish_key_rejected": (
            "Fish rejected the API key, so speech to text will keep failing. Do not retry. "
            f"{_SETUP} (Update the plugin's fish_api_key setting.)"
        ),
        "recognition_failed": (
            "Fish speech recognition failed (network or a Fish outage). "
            "Try once more, and if it fails again continue in text."
        ),
        "audio_unavailable": (
            "No usable audio device: PortAudio or a microphone or speaker is missing. "
            f"Voice is unavailable. {_SETUP}"
        ),
        "engine_closed": f"The voice daemon is shutting down. {_SETUP}",
        "not_running": f"The voice daemon is not running and could not be started. {_SETUP}",
        "unreachable": f"The voice daemon could not be reached. {_SETUP}",
        "start_failed": f"The voice daemon did not start ({e}). {_SETUP}",
        "unsafe_state": f"The daemon's state folder is not private ({e}). {_SETUP}",
        "protocol": f"The running daemon is a different version ({e}). {_SETUP}",
        "unauthorized": f"The daemon refused this server's token. {_SETUP}",
    }
    return messages.get(e.code) or f"The voice daemon said: {e}"


_NOT_STARTED: Final = (
    "The voice daemon is not running yet. That is normal: the next speak, listen or converse "
    "call starts it."
)


def _never_arrived(e: DaemonError) -> bool:
    """Say whether a request surely reached no daemon, so sending it again cannot repeat it.

    That is no state file, or a refused connection: nothing listens on the port. A timeout or a
    connection dropped mid-request is also ``unreachable``, but the daemon may already be
    speaking the text, and a retry would say it twice.
    """
    if e.code == "not_running":
        return True
    cause = e.__cause__
    return e.code == "unreachable" and isinstance(
        getattr(cause, "reason", cause), ConnectionRefusedError
    )


class VoiceBridge:
    """The tools' logic: each call forwards to the daemon and words the answer for Claude.

    Parameters
    ----------
    settings : VoiceSettings
        The state folder, session id and modes.
    connect : Callable, optional
        Builds a client from the state folder. ``DaemonClient.from_state`` by default.
    start : Callable, optional
        Starts the daemon: ``start_background`` by default.
    """

    def __init__(
        self,
        settings: VoiceSettings,
        *,
        connect: Connect = DaemonClient.from_state,
        start: Start = start_background,
    ) -> None:
        self.settings = settings
        self._connect = connect
        self._start = start

    def _client(self) -> DaemonClient:
        return self._connect(self.settings.directory)

    def _call[T](self, operation: Callable[[DaemonClient], T]) -> T:
        """Run ``operation``, starting the daemon and trying once more if it is not running."""
        try:
            return operation(self._client())
        except DaemonError as first:
            if not _never_arrived(first):
                raise ToolError(explain(first)) from first
            _log.info("the voice daemon is not running (%s); starting it", first)
        try:
            self._start(self.settings.directory, listen_mode=self.settings.listen_mode)
            return operation(self._client())
        except DaemonError as e:
            raise ToolError(explain(e)) from e
        except OSError as e:
            raise ToolError(f"The voice daemon could not be started: {e}. {_SETUP}") from e

    @staticmethod
    def _wait(timeout_s: float | None) -> float:
        wanted = DEFAULT_LISTEN_S if timeout_s is None else timeout_s
        return min(max(wanted, 1.0), MAX_LISTEN_S)

    def converse(self, message: str, *, listen: bool, timeout_s: float | None) -> str:
        """Speak ``message``, then wait for the user's reply.

        Parameters
        ----------
        message : str
            What to say.
        listen : bool
            Listen after speaking.
        timeout_s : float or None
            How long to wait for the user to start speaking.

        Returns
        -------
        str
            The transcript, with a note when the user interrupted, or what happened instead.

        Raises
        ------
        ToolError
            When the daemon cannot be reached or started, or speech or recognition failed.
        """
        wait = self._wait(timeout_s)
        session = self.settings.session
        reply = self._call(
            lambda c: c.converse(message, session=session, listen=listen, timeout_s=wait)
        )
        spoken: dict[str, Any] = reply["speak"]
        if spoken["error"]:
            raise ToolError(f"Speech failed: {spoken['error']}. Continue in text.")
        note = ""
        if spoken["interrupted_by"] == "barge_in":
            note = f'\n\n(user interrupted after: "{spoken["heard"]}")'
        if spoken["interrupted_by"] == "stop":
            return "The user stopped the speech. They have not answered."
        heard: dict[str, Any] | None = reply["listen"]
        if heard is None:
            return "Spoken. Not listening for a reply." + note
        return self._transcript(heard, wait) + note

    @staticmethod
    def _transcript(heard: dict[str, Any], wait: float) -> str:
        if heard.get("text"):
            return str(heard["text"])
        if heard.get("muted"):
            return "The microphone is muted, so nothing was heard. Ask the user to unmute."
        return f"No speech heard in {wait:g} seconds."

    def speak(self, message: str) -> str:
        """Say ``message`` and return at once.

        Parameters
        ----------
        message : str
            What to say.

        Returns
        -------
        str
            A confirmation.

        Raises
        ------
        ToolError
            When the daemon cannot be reached or started, or refuses the text.
        """
        session = self.settings.session
        sent = self._call(lambda c: c.speak(message, session=session, wait=False, unless_mod=True))
        if sent.get("skipped"):
            return (
                "Not spoken: the hands-free mod speaks what you write as you write it, "
                "so write this in your reply for the user to hear it."
            )
        return "Speaking."

    def listen(self, timeout_s: float | None) -> str:
        """Wait for the user to say something.

        Parameters
        ----------
        timeout_s : float or None
            How long to wait for the user to start speaking.

        Returns
        -------
        str
            The transcript, or why there is none.

        Raises
        ------
        ToolError
            When the daemon cannot be reached or started, or recognition failed.
        """
        wait = self._wait(timeout_s)
        session = self.settings.session
        heard = self._call(lambda c: c.listen(session=session, timeout_s=wait))
        return self._transcript(heard, wait)

    def status(self) -> dict[str, Any]:
        """Describe the daemon without starting it.

        Returns
        -------
        dict
            ``running``, and when it does: ``state``, ``listen_mode``, ``muted``,
            ``voice_id``, ``floor``, whether this session holds it, ``speak_mode``, whether a
            hands-free mod is attached to this session, and so whether the replies Claude
            writes are read aloud as it writes them.
        """
        try:
            status = self._client().status()
        except DaemonError as e:
            # No daemon yet is normal: this tool never starts one, and the next voice call does.
            detail = _NOT_STARTED if e.code == "not_running" else explain(e)
            # No daemon means nothing is read aloud, so say so rather than leave Claude guessing.
            return {
                "running": False,
                "speak_mode": self.settings.speak_mode,
                "hands_free_mod_attached": False,
                "written_replies_are_spoken": False,
                "detail": detail,
            }
        has_mod = self.settings.session in status.get("mods", [])
        return {
            "running": True,
            "state": status["state"],
            "listen_mode": status["listen_mode"],
            "muted": status["muted"],
            "voice_id": status["voice_id"],
            "floor": status["floor"],
            "this_session_has_the_floor": status["floor"] == self.settings.session,
            "speak_mode": self.settings.speak_mode,
            "hands_free_mod_attached": has_mod,
            "written_replies_are_spoken": has_mod and self.settings.speak_mode == "all",
        }

    def set_voice(self, voice_id: str) -> str:
        """Speak in another Fish voice from now on.

        Parameters
        ----------
        voice_id : str
            A Fish voice (reference model) id.

        Returns
        -------
        str
            The voice in effect.

        Raises
        ------
        ToolError
            When the daemon cannot be reached or started, or the id is blank.
        """
        reply = self._call(lambda c: c.set_voice(voice_id))
        return f"Voice set to {reply['voice_id']}."

    def stop(self) -> str:
        """Cut off this session's speech and listen in progress, not other sessions'.

        Returns
        -------
        str
            A confirmation. Nothing is started when the daemon is not running.

        Raises
        ------
        ToolError
            When the daemon is running but refuses, or the request may have reached it but
            got no answer.
        """
        try:
            self._client().stop(session=self.settings.session)
        except DaemonError as e:
            if _never_arrived(e):  # a timeout or a dropped reply may have reached a daemon
                return "Nothing to stop: the voice daemon is not running."
            raise ToolError(explain(e)) from e
        return "Stopped."


def instructions(speak_mode: SpeakMode) -> str:
    """Write the server's instructions for Claude.

    Parameters
    ----------
    speak_mode : {"all", "final", "off"}
        The plugin's setting.

    Returns
    -------
    str
        What the model is told when the server connects.
    """
    mode = {
        "all": (
            "Speak mode is all. With the hands-free mod on, the prose you write in your reply is "
            "read aloud as you write it: your text is your voice, so when you answer in text the "
            "user hears it, and speak is not needed (it says so and does nothing). Code blocks "
            "and tables are skipped and stay on screen, so say in prose what they show. Without "
            "the mod, say a short line with speak before long work and sum up with speak when "
            "you finish."
        ),
        "final": (
            "Speak mode is final. Do not narrate. Your last reply of each turn is read aloud "
            "for you by a hook when you finish, so keep its first sentences speakable. Call "
            "converse only when you need the user to answer. In a turn where you used converse "
            "or speak, the hook stays quiet so nothing is said twice: if the user should hear "
            "how it ended, say that with speak."
        ),
        "off": (
            "Speak mode is off. Nothing you write is read aloud. Do not speak unless the user "
            "asks you to, or you need a spoken answer: then use converse."
        ),
    }[speak_mode]
    return (
        "This is a spoken conversation. The user hears you and talks back, and may not be "
        "looking at the screen.\n"
        "A message that starts with [voice] is the user's speech, transcribed by Fish by the "
        "hands-free mod; messages without it were typed. Answer it as something you heard: "
        "never say you cannot hear them, that you only got text, or that you did not use "
        "voice. A transcript can mishear a word or keep filler words, so read it for what they "
        "meant.\n"
        f"{mode}\n"
        "If you are unsure whether you are being heard, voice_status says whether the mod is "
        "attached and whether your written replies are spoken. "
        "converse speaks and then listens for one reply: use it to ask a question and wait for "
        "the answer. speak says something and returns at once. listen waits for the user's "
        "next words. stop cuts speech off.\n"
        "Talk like a colleague at the next desk: short, plain sentences, no headings, tables or "
        "markdown in what is heard. Say enough that the user does not need to look: give the "
        'answer itself, not "it\'s on screen". Write file paths, code names and flags '
        "exactly as they are, such as packages/voice/tests/test_call.py: the daemon turns them "
        'into natural speech. Never spell out their symbols yourself (no "underscore", '
        '"slash" or "dot py"), which sounds worse. A long path is shortened to '
        "its file and folder, so when two files share a name, say which package in words. "
        "Read out a whole code "
        "block, diff, log or long list only if asked: sum it up and offer the detail. If "
        "converse reports that the user interrupted, treat what they said as their answer. If "
        "a voice tool fails, tell the user once, then carry on in text and do not retry in a "
        "loop."
    )


def build_server(bridge: VoiceBridge) -> MCPServer:
    """Build the MCP server around a bridge.

    Parameters
    ----------
    bridge : VoiceBridge
        What the tools call.

    Returns
    -------
    MCPServer
        The server, with the six voice tools and the instructions.
    """
    server = MCPServer(
        "fish-voice", instructions=instructions(bridge.settings.speak_mode), version="1"
    )
    quiet = ToolAnnotations(open_world_hint=False)
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=quiet)
    def converse(message: str, listen: bool = True, timeout_s: float | None = None) -> str:
        """Say something aloud, then listen for the user's reply and return what they said.

        Use it to ask a question or hand the turn over. Set listen=false to speak without
        listening. timeout_s is how long to wait for them to start speaking (default 30).
        """
        return bridge.converse(message, listen=listen, timeout_s=timeout_s)

    @server.tool(annotations=quiet)
    def speak(message: str) -> str:
        """Say something aloud and carry on without waiting. For progress notes and results."""
        return bridge.speak(message)

    @server.tool(annotations=quiet)
    def listen(timeout_s: float | None = None) -> str:
        """Wait for the user to say something and return it. timeout_s defaults to 30."""
        return bridge.listen(timeout_s)

    @server.tool(annotations=read_only)
    def voice_status() -> dict[str, Any]:
        """Say whether the voice daemon is running, what it is doing, and which voice it uses."""
        return bridge.status()

    @server.tool(annotations=quiet)
    def set_voice(voice_id: str) -> str:
        """Speak in another Fish voice, by its voice id, from now on."""
        return bridge.set_voice(voice_id)

    @server.tool(annotations=quiet)
    def stop() -> str:
        """Cut off the speech or the listen in progress."""
        return bridge.stop()

    return server


def main() -> int:
    """Run the server on stdio until Claude Code closes it.

    Returns
    -------
    int
        0 after a normal exit.
    """
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(message)s"
    )
    build_server(VoiceBridge(VoiceSettings.from_env())).run()
    return 0
