"""A small client for the daemon, on the standard library: the CLI and the MCP server use it."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import Any, Final

from fish_audio_suite_daemon.config import state_dir
from fish_audio_suite_daemon.protocol import PROTOCOL
from fish_audio_suite_daemon.state import StateFile, folder_problem, read_state

__all__ = ["DaemonClient", "DaemonError", "answers", "find_running"]

type Json = dict[str, Any]

_QUICK_S: Final = 10.0
_STREAM_IDLE_S: Final = 60.0
# The environment's proxy settings must never see the daemon's token.
_OPENER: Final = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class DaemonError(Exception):
    """A request to the daemon failed.

    Parameters
    ----------
    message : str
        What went wrong.
    status : int, optional
        The HTTP status, 0 when the daemon could not be reached.
    code : str, optional
        The daemon's error code, ``unreachable`` or ``not_running`` for a client-side failure.
    fatal : bool, optional
        The daemon's ``fatal`` flag: retrying will fail the same way until something is fixed.

    Attributes
    ----------
    status : int
        As the parameter.
    code : str
        As the parameter.
    fatal : bool
        As the parameter.
    """

    def __init__(
        self, message: str, *, status: int = 0, code: str = "unreachable", fatal: bool = False
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.fatal = fatal


class DaemonClient:
    """Talks to one running daemon.

    Parameters
    ----------
    port : int
        The daemon's loopback port.
    token : str
        Its bearer token.
    timeout_s : float, optional
        The socket timeout of the quick calls. ``speak``, ``listen`` and ``converse`` wait as
        long as the daemon takes.

    Examples
    --------
    >>> client = DaemonClient.from_state()  # doctest: +SKIP
    >>> client.converse("Ready for the next step?", session="repo-a")  # doctest: +SKIP
    """

    def __init__(self, port: int, token: str, *, timeout_s: float = _QUICK_S) -> None:
        self._base = f"http://127.0.0.1:{port}"
        self._token = token
        self._timeout_s = timeout_s

    @classmethod
    def from_state(
        cls, directory: Path | None = None, *, timeout_s: float = _QUICK_S
    ) -> DaemonClient:
        """Connect with the port and token in the state file.

        Parameters
        ----------
        directory : Path or None, optional
            The state folder. ``config.state_dir()`` when None.
        timeout_s : float, optional
            The socket timeout of the quick calls.

        Returns
        -------
        DaemonClient
            A client for the daemon that wrote the file. It may be dead: the first call says.

        Raises
        ------
        DaemonError
            With code ``not_running`` when there is no state file, ``unsafe_state`` when the
            state folder is a link or open to or owned by another user, and ``protocol`` when
            the daemon speaks another protocol version.
        """
        directory = directory or state_dir()
        problem = folder_problem(directory)
        if problem is not None:  # another user could have written the file: trust no port in it
            raise DaemonError(f"refusing the state folder: {problem}", code="unsafe_state")
        state = read_state(directory)
        if state is None:
            raise DaemonError("the voice daemon is not running", code="not_running")
        return cls.from_file(state, timeout_s=timeout_s)

    @classmethod
    def from_file(cls, state: StateFile, *, timeout_s: float = _QUICK_S) -> DaemonClient:
        """Connect with a state file already read.

        Parameters
        ----------
        state : StateFile
            Where the daemon is and its token.
        timeout_s : float, optional
            The socket timeout of the quick calls.

        Returns
        -------
        DaemonClient
            The client.

        Raises
        ------
        DaemonError
            With code ``protocol`` when the daemon speaks another protocol version.
        """
        if state.protocol != PROTOCOL:
            raise DaemonError(
                f"the daemon speaks protocol {state.protocol}, this client {PROTOCOL}",
                code="protocol",
            )
        return cls(state.port, state.token, timeout_s=timeout_s)

    def _request(
        self, method: str, path: str, body: Json | None = None, *, timeout_s: float | None
    ) -> Json:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(  # noqa: S310 - a fixed http://127.0.0.1 URL
            self._base + path,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with _OPENER.open(request, timeout=timeout_s) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as e:
            raise self._error(e) from e
        except (urllib.error.URLError, OSError) as e:
            raise DaemonError(f"cannot reach the voice daemon: {e}") from e

    @staticmethod
    def _error(e: urllib.error.HTTPError) -> DaemonError:
        try:
            with e:  # an unclosed HTTPError leaks its body's temporary file
                detail = json.loads(e.read())
            return DaemonError(
                str(detail.get("message", e.reason)),
                status=e.code,
                code=str(detail.get("error", "error")),
                fatal=bool(detail.get("fatal", False)),
            )
        except (ValueError, AttributeError):
            return DaemonError(str(e.reason), status=e.code, code="error")

    def _post(self, path: str, body: Json | None = None, *, wait: bool = False) -> Json:
        return self._request("POST", path, body or {}, timeout_s=None if wait else self._timeout_s)

    def status(self) -> Json:
        """Ask what the daemon is doing.

        Returns
        -------
        dict
            ``state``, ``listen_mode``, ``armed``, ``muted``, ``voice_id``, ``floor``,
            ``protocol``, ``version`` and ``pid``.
        """
        return self._request("GET", "/v1/status", timeout_s=self._timeout_s)

    def speak(
        self,
        text: str,
        *,
        session: str | None = None,
        wait: bool = True,
        final: bool = False,
        unless_mod: bool = False,
    ) -> Json:
        """Speak.

        Parameters
        ----------
        text : str
            What to say.
        session : str or None, optional
            The calling session, which takes the floor.
        wait : bool, optional
            Wait for the speech to end. When False the daemon answers at once and reports the
            result as a ``speak_done`` event.
        final : bool, optional
            Read a session's answer at the end of its turn: skipped when that session spoke
            or conversed since its last final speech.
        unless_mod : bool, optional
            Skip the speech when the session's hands-free mod already says its replies as they
            are written.

        Returns
        -------
        dict
            ``completed``, ``heard``, ``interrupted_by`` and ``error``; ``accepted`` when
            ``wait`` is False. ``skipped``: True when the speech was left out, as a ``final``
            or ``unless_mod`` one can be.
        """
        body: Json = {"text": text, "wait": wait}
        if session is not None:
            body["session"] = session
        if final:
            body["final"] = True
        if unless_mod:
            body["unless_mod"] = True
        return self._post("/v1/speak", body, wait=wait)

    def speak_stream(self, *, session: str, stream: str, text: str = "", end: bool = False) -> Json:
        """Speak a reply as it is written.

        Parameters
        ----------
        session : str
            The session the text belongs to.
        stream : str
            The stream's name. A new name opens a stream.
        text : str, optional
            The next piece of the reply.
        end : bool, optional
            No more pieces are coming.

        Returns
        -------
        dict
            ``accepted``, and ``active``: False when the stream had ended already.
        """
        body: Json = {"session": session, "stream": stream, "text": text, "end": end}
        return self._post("/v1/speak/stream", body)

    def set_mod(
        self,
        session: str,
        *,
        attached: bool,
        speak_mode: str = "all",
        aliases: Sequence[str] = (),
    ) -> Json:
        """Say that a hands-free mod is attached to a session, or gone.

        Parameters
        ----------
        session : str
            The session the mod runs in.
        attached : bool
            Whether it is there. The daemon forgets it after a while unless it is repeated.
        speak_mode : str, optional
            ``all``, ``final`` or ``off``: what the mod speaks.
        aliases : Sequence of str, optional
            Later ids of the mod's conversation (after a ``/resume`` or ``/clear``), which hooks
            name instead of ``session``.

        Returns
        -------
        dict
            ``attached`` and ``speak_mode``.
        """
        body: Json = {"session": session, "attached": attached, "speak_mode": speak_mode}
        if aliases:
            body["aliases"] = list(aliases)
        return self._post("/v1/mod", body)

    def working(
        self,
        session: str,
        *,
        tool: str | None = None,
        tool_input: dict[str, str] | None = None,
        done: bool = False,
        at: float | None = None,
        tool_id: str | None = None,
        finished: bool = False,
    ) -> Json:
        """Tell the daemon what a session's Claude is doing, for its holding phrases.

        Parameters
        ----------
        session : str
            The Claude Code session.
        tool : str or None, optional
            The tool that is starting.
        tool_input : dict or None, optional
            Short fields of its input (``holding.tool_input_summary``).
        done : bool, optional
            The turn is over.
        at : float or None, optional
            When the hook started, in epoch seconds, so the daemon can put late requests in
            order.
        tool_id : str or None, optional
            The tool call's id, which pairs its start with its end.
        finished : bool, optional
            The tool finished (``PostToolUse``).

        Returns
        -------
        dict
            ``holding``: whether phrases may be said for the turn.
        """
        body: Json = {"session": session, "done": done}
        if at is not None:
            body["at"] = at
        if tool_id:
            body["tool_id"] = tool_id
        if finished:
            body["finished"] = True
        if tool is not None:
            body["tool"] = tool
        if tool_input:
            body["input"] = tool_input
        return self._post("/v1/working", body)

    def poll_events(self, after: int | None = None, *, timeout_s: float = 20.0) -> Json:
        """Wait for events after one already seen, without holding a stream open.

        Parameters
        ----------
        after : int or None, optional
            The ``seq`` of the last event seen. None asks where the stream is now.
        timeout_s : float, optional
            How long the daemon may wait for news (it holds at most 25 s).

        Returns
        -------
        dict
            ``events`` (oldest first), ``seq`` (the latest) and ``lost`` (events that fell out
            of the daemon's replay window since ``after``).
        """
        query = "" if after is None else f"?after={after}&timeout_s={timeout_s}"
        return self._request("GET", "/v1/events/poll" + query, timeout_s=timeout_s + 5.0)

    def listen(self, *, session: str | None = None, timeout_s: float | None = None) -> Json:
        """Listen for one utterance.

        Parameters
        ----------
        session : str or None, optional
            The calling session, which takes the floor.
        timeout_s : float or None, optional
            Give up when speech has not started in this many seconds.

        Returns
        -------
        dict
            ``text`` (None when nothing was heard) and ``duration_s``.
        """
        body: Json = {}
        if session is not None:
            body["session"] = session
        if timeout_s is not None:
            body["timeout_s"] = timeout_s
        return self._post("/v1/listen", body, wait=True)

    def converse(
        self,
        text: str,
        *,
        session: str | None = None,
        listen: bool = True,
        timeout_s: float | None = None,
    ) -> Json:
        """Speak, then listen for the answer.

        Parameters
        ----------
        text : str
            What to say.
        session : str or None, optional
            The calling session, which takes the floor.
        listen : bool, optional
            Listen after speaking.
        timeout_s : float or None, optional
            The listen's timeout.

        Returns
        -------
        dict
            ``speak`` and ``listen``, each as its own method returns it.
        """
        body: Json = {"text": text, "listen": listen}
        if session is not None:
            body["session"] = session
        if timeout_s is not None:
            body["timeout_s"] = timeout_s
        return self._post("/v1/converse", body, wait=True)

    def play(self, sound: str) -> Json:
        """Play an earcon through the daemon's speaker.

        Parameters
        ----------
        sound : str
            ``ready``, ``done``, ``attention`` or ``error``.

        Returns
        -------
        dict
            ``accepted``, at once: the sound plays in the background, or is dropped when the
            daemon is busy speaking or listening.
        """
        return self._post("/v1/play", {"sound": sound})

    def stop(self, *, session: str | None = None) -> Json:
        """Stop the speech or the listen in progress.

        Parameters
        ----------
        session : str or None, optional
            Stop only this session's calls and streams (and the toggle listen, when it holds
            the floor). Everything when None.

        Returns
        -------
        dict
            ``stopped``.
        """
        return self._post("/v1/stop", None if session is None else {"session": session})

    def mute(self, muted: bool) -> Json:
        """Mute or unmute listening.

        Parameters
        ----------
        muted : bool
            True to stop listening.

        Returns
        -------
        dict
            ``muted``.
        """
        return self._post("/v1/mute", {"muted": muted})

    def set_voice(self, voice_id: str) -> Json:
        """Speak in another Fish voice.

        Parameters
        ----------
        voice_id : str
            A Fish voice id.

        Returns
        -------
        dict
            ``voice_id`` in effect.
        """
        return self._post("/v1/voice", {"voice_id": voice_id})

    def set_listen_mode(self, mode: str) -> Json:
        """Switch the listening mode without restarting the daemon.

        Parameters
        ----------
        mode : {"toggle", "always-on"}
            The mode from now on. A change ends the background listen; it does not arm.

        Returns
        -------
        dict
            ``listen_mode`` in effect and ``armed``.
        """
        return self._post("/v1/listen-mode", {"mode": mode})

    def claim_floor(self, session: str) -> Json:
        """Make a session the one that background utterances are addressed to.

        Parameters
        ----------
        session : str
            The claimant.

        Returns
        -------
        dict
            ``floor``.
        """
        return self._post("/v1/floor", {"session": session})

    def arm(self, *, timeout_s: float | None = None) -> Json:
        """Start listening in the background (the toggle key, or the always-on loop).

        Parameters
        ----------
        timeout_s : float or None, optional
            Toggle mode: stop after this many seconds without an utterance.

        Returns
        -------
        dict
            ``armed`` and ``listen_mode``, and ``toggled_off`` when it ended a toggle listen.
        """
        return self._post("/v1/arm", {} if timeout_s is None else {"timeout_s": timeout_s})

    def disarm(self) -> Json:
        """Stop the background listen.

        Returns
        -------
        dict
            ``armed``: False.
        """
        return self._post("/v1/disarm")

    def shutdown(self) -> Json:
        """Ask the daemon to exit.

        Returns
        -------
        dict
            ``shutting_down``.
        """
        return self._post("/v1/shutdown")

    def events(self, *, idle_timeout_s: float | None = _STREAM_IDLE_S) -> Generator[Json]:
        """Follow the daemon's event stream.

        Parameters
        ----------
        idle_timeout_s : float or None, optional
            Raise when nothing, not even a keepalive, arrives for this long. None waits forever.

        Yields
        ------
        dict
            Each event, starting with ``hello``. Close the generator to disconnect.

        Raises
        ------
        DaemonError
            If the daemon cannot be reached or ends the stream with an error status.
        """
        request = urllib.request.Request(  # noqa: S310 - a fixed http://127.0.0.1 URL
            self._base + "/v1/events",
            headers={"Authorization": f"Bearer {self._token}", "Accept": "text/event-stream"},
        )
        try:
            with _OPENER.open(request, timeout=idle_timeout_s) as response:
                data: list[str] = []
                for raw in response:
                    line = raw.decode("utf-8").rstrip("\r\n")
                    if line.startswith("data:"):
                        data.append(line[5:].lstrip())
                    elif not line and data:
                        yield json.loads("\n".join(data))
                        data = []
        except urllib.error.HTTPError as e:
            raise self._error(e) from e
        except (urllib.error.URLError, OSError) as e:
            raise DaemonError(f"the event stream ended: {e}") from e


def answers(state: StateFile) -> bool:
    """Say whether a daemon answers on the port a state file names.

    Parameters
    ----------
    state : StateFile
        The state file's contents.

    Returns
    -------
    bool
        True when ``/v1/status`` answers, or answers 401 (a daemon with another token).
        The port is probed whatever protocol the file names, so a file left by another
        version is stale when nothing answers.
    """
    try:
        DaemonClient(state.port, state.token, timeout_s=2.0).status()
    except DaemonError as e:
        return e.code == "unauthorized"
    return True


def find_running(directory: Path) -> StateFile | None:
    """Return the state of a daemon that answers ``/v1/status``.

    Parameters
    ----------
    directory : Path
        The state folder.

    Returns
    -------
    StateFile or None
        None when there is no state file or nothing answers, which is a stale file.
    """
    state = read_state(directory)
    return state if state is not None and answers(state) else None
