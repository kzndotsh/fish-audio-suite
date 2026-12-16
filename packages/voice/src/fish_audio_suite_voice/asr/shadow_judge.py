"""The shadow end-of-turn trial: judges asked on each pause, whose answers are only logged.

While Fish's realtime recogniser hears a turn, every time the user goes quiet for
``ShadowTune.pause_ms`` the judges are asked whether the turn is over, from the words heard
so far and the last thing the bot said. Each answer is logged as a ``shadow.judge`` line
with its probability and how long it took. When the turn ends, a ``shadow.pause`` line per
pause says whether it really was the end (no voice came after it) and how long the turn
took to end from that last voice. Nothing here changes when a turn ends:
``scripts/shadow_report.py`` reads the logs and says whether a judge would have ended turns
sooner without cutting anyone off.

The judges are the local words check (kit's ``judge_turn``, 1 or 0) and decision models
that answer a yes/no question with a probability: TypeSafe's Jev, Cloudflare's Clef 2,
Liquid AI's d1.2 and d1.3-ultra and Perplexity's free Decider 1.3 and Decider Flash 1.3,
all through OpenRouter's Decisions API on one key, and ``local``, any open decision model served on this machine by a
Jev-compatible server such as Ollaya or Ollama, with no key. Each model is sent the words
and the bot's last line, nothing else.

``prosody`` is the one judge that hears the voice instead of reading the words: at each
pause it scores the last 500 ms of mic audio against the speaker's own loudness and pitch
(``asr.prosody``), on this machine, with no key. It also logs a ``shadow.prosody`` line with
the raw cues, so the thresholds can be tuned from the trial.

``smart-turn`` hears the voice too: at each pause, Pipecat's Smart Turn v3.2 (``asr.smart_turn``)
scores the last 8 s of the turn's audio, the pause included, on this machine with no key. It
needs the ``turn`` extra (onnxruntime) and fetches its 8 MB model once.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import importlib.util
import secrets
import threading
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import httpx

from fish_audio_suite_kit import judge_turn
from fish_audio_suite_voice.asr.prosody import (
    FrameCues,
    ProsodyBaseline,
    frame_cues,
    judge_prosody,
)
from fish_audio_suite_voice.asr.smart_turn import AudioTurnJudge, SmartTurn, shared_smart_turn
from fish_audio_suite_voice.capture.pcm import BYTES_PER_S
from fish_audio_suite_voice.config.tune import ShadowJudgeName, ShadowTune
from fish_audio_suite_voice.logutil.debug import debug, warn

__all__ = [
    "DONE_QUESTION",
    "ShadowJudges",
    "ShadowTurn",
    "decision_probability",
    "open_shadow_judges",
    "watching",
]

# How often the watch looks for a pause, and the longest a judge may take before its answer
# is logged as a timeout. The answer is only logged, so a slow one costs nothing but data.
_POLL_S: Final = 0.03
_JUDGE_TIMEOUT_S: Final = 3.0
_CONNECT_S: Final = 2.0
_KEEPALIVE_S: Final = 120.0
# How long closing the session waits for answers still on their way.
_CLOSE_WAIT_S: Final = 3.0
# The recent frames a turn keeps for the prosody judge: the longest pause setting (1 s) and
# the 500 ms before it, in 30 ms frames, with a little to spare.
_PROSODY_FRAMES: Final = 54
# The audio a turn keeps for the smart-turn judge: the 8 s it hears.
_SMART_TURN_BYTES: Final = 8 * BYTES_PER_S
_QUESTION: Final = "done"
DONE_QUESTION: Final[dict[str, Any]] = {
    "type": "noul",
    "instructions": (
        "The user is talking to a voice assistant and has just gone quiet. Has the user "
        "finished their turn, so the assistant should answer now?"
    ),
    "criteria": {
        "true": "The user's thought is complete and they are waiting for an answer.",
        "false": "The user is mid-thought, pausing to think, or trailing off, and will go on.",
    },
}
_OPENROUTER_URL: Final = "https://openrouter.ai/api/v1/decisions"
# The OpenRouter model each hosted judge asks.
_OPENROUTER_MODELS: Final[Mapping[str, str]] = {
    "jev": "typesafe/jev-1.14",
    "clef": "cloudflare/clef-2",
    "d1.2": "liquid/d1.2",
    "d1-ultra": "liquid/d1.3-ultra",
    "pplx": "perplexity/pplx-decider-flash-v1.3:free",
    "pplx-full": "perplexity/pplx-decider-v1.3:free",
}


class _Judge(Protocol):
    @property
    def name(self) -> str: ...

    async def __call__(self, reply: str, words: str, /) -> float: ...


@dataclass(frozen=True, slots=True)
class _WordsJudge:
    """The local check on the words: 1 when ``judge_turn`` calls them finished, else 0."""

    name: str = "words"

    async def __call__(self, _reply: str, words: str) -> float:
        return 1.0 if judge_turn(words).finished else 0.0


@dataclass(frozen=True, slots=True)
class _DecisionJudge:
    """A hosted decision model asked the yes/no ``DONE_QUESTION``."""

    name: str
    url: str
    model: str
    headers: Mapping[str, str] = field(repr=False)
    client: httpx.AsyncClient = field(repr=False)

    async def __call__(self, reply: str, words: str) -> float:
        body = {
            "model": self.model,
            "state": {"assistant_last_said": reply, "user_words_so_far": words},
            "questions": {_QUESTION: DONE_QUESTION},
        }
        response = await self.client.post(self.url, json=body, headers=dict(self.headers))
        response.raise_for_status()
        return decision_probability(response.json())


@dataclass(frozen=True, slots=True)
class _AudioJudge:
    """The smart-turn model on one pause's audio, run in a worker thread."""

    model: AudioTurnJudge = field(repr=False)
    pcm: bytes = field(repr=False)
    name: str = "smart-turn"

    async def __call__(self, _reply: str, _words: str) -> float:
        return await asyncio.to_thread(self.model.probability, self.pcm)


def decision_probability(body: object) -> float:
    """Return the yes probability of the ``done`` question from a decision model's answer.

    Parameters
    ----------
    body : object
        The JSON answer, from OpenRouter or a Jev-compatible server.

    Returns
    -------
    float
        The ``noul`` probability, 0 to 1.

    Raises
    ------
    ValueError
        When the answer has no probability for the question, or it is out of range.

    Examples
    --------
    >>> decision_probability({"answers": {"done": {"type": "noul", "noul": 0.96}}})
    0.96
    """
    answers = body.get("answers") if isinstance(body, dict) else None
    answer = answers.get(_QUESTION) if isinstance(answers, dict) else None
    value = answer.get("noul") if isinstance(answer, dict) else None
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
        msg = f"no probability for {_QUESTION!r} in the answer"
        raise ValueError(msg)
    return float(value)


def _judge(name: ShadowJudgeName, tune: ShadowTune, client: httpx.AsyncClient) -> _Judge | None:
    """Build one judge, or None with a warning when its key is missing."""
    if name in {"prosody", "smart-turn"}:
        return None  # asked by ShadowTurn itself, from the audio
    if name == "words":
        return _WordsJudge()
    if name == "local":
        url = tune.local_url.rstrip("/") + "/v1/systemone"
        return _DecisionJudge(name, url, tune.local_model, {}, client)
    if not tune.openrouter_key:
        warn(f"fish-voice: the {name} shadow judge needs OPENROUTER_API_KEY, leaving it out")
        return None
    headers = {"Authorization": f"Bearer {tune.openrouter_key}"}
    return _DecisionJudge(name, _OPENROUTER_URL, _OPENROUTER_MODELS[name], headers, client)


def open_shadow_judges(tune: ShadowTune, stt_provider: str) -> ShadowJudges | None:
    """Open the shadow trial's judges for a session, or None when the trial is off.

    Parameters
    ----------
    tune : ShadowTune
        The judges and their keys.
    stt_provider : str
        The session's recogniser. The trial runs only on ``fish-realtime``.

    Returns
    -------
    ShadowJudges or None
        None when no judge is listed, none has its key (or, for ``smart-turn``, onnxruntime),
        or the recogniser does not stream.
    """
    if not tune.judges:
        return None
    if stt_provider != "fish-realtime":
        warn(
            "fish-voice: FISH_VOICE_SHADOW_JUDGES needs FISH_VOICE_STT=fish-realtime, so it is off"
        )
        return None
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(_JUDGE_TIMEOUT_S, connect=_CONNECT_S),
        limits=httpx.Limits(keepalive_expiry=_KEEPALIVE_S),
    )
    judges = [j for name in tune.judges if (j := _judge(name, tune, client)) is not None]
    prosody = "prosody" in tune.judges
    audio = _smart_turn(tune) if "smart-turn" in tune.judges else None
    if not judges and not prosody and audio is None:
        return None
    names = [j.name for j in judges] + (["prosody"] if prosody else [])
    names += ["smart-turn"] if audio is not None else []
    debug("shadow.open judges={} pause={}ms", ",".join(names), tune.pause_ms)
    return ShadowJudges(
        judges, pause_ms=tune.pause_ms, client=client, prosody=prosody, audio_judge=audio
    )


def _smart_turn(tune: ShadowTune) -> SmartTurn | None:
    """Return the smart-turn judge, or None with a warning when onnxruntime is missing."""
    if importlib.util.find_spec("onnxruntime") is None:
        warn(
            "fish-voice: the smart-turn shadow judge needs onnxruntime "
            "(install fish-audio-suite-voice[turn]), leaving it out"
        )
        return None
    model = shared_smart_turn(tune.smart_turn_model)
    # Fetch and open the model now, off the event loop, so the first pause is not spent on it.
    threading.Thread(target=_load, args=(model,), name="smart-turn-load", daemon=True).start()
    return model


def _load(model: SmartTurn) -> None:
    """Open the smart-turn model, warning instead of raising: the trial must not stop a turn."""
    try:
        model.load()
    except Exception as exc:  # noqa: BLE001 - its pauses log the error again; the session goes on
        warn(f"fish-voice: the smart-turn shadow judge could not load its model: {exc}")


class ShadowJudges:
    """The session's judges and the answers still on their way.

    Parameters
    ----------
    judges : list of judges
        Each takes the bot's last line and the words so far and returns P(turn is over).
    pause_ms : int
        Quiet after the last voiced audio before they are asked.
    client : httpx.AsyncClient or None, optional
        Closed with the session. None when no judge needs one.
    clock : Callable, optional
        ``time.perf_counter`` unless a test fakes it. The mic's frame times use the same.
    prosody : bool, optional
        Whether the ``prosody`` judge is asked too. It keeps the speaker's voice over the
        session to compare each pause with.
    audio_judge : AudioTurnJudge or None, optional
        The ``smart-turn`` judge, asked in a worker thread with the turn's last 8 s of audio.
        None leaves it out.
    """

    def __init__(
        self,
        judges: list[_Judge],
        *,
        pause_ms: int,
        client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] = time.perf_counter,
        prosody: bool = False,
        audio_judge: AudioTurnJudge | None = None,
    ) -> None:
        self.judges: list[_Judge] = judges
        self.audio_judge: AudioTurnJudge | None = audio_judge
        self.baseline: ProsodyBaseline | None = ProsodyBaseline() if prosody else None
        self.pause_s: float = pause_ms / 1000
        self.clock: Callable[[], float] = clock
        self._client = client
        self._pending: set[asyncio.Task[None]] = set()

    def turn(self, reply: str) -> ShadowTurn:
        """Start watching one turn.

        Parameters
        ----------
        reply : str
            The last thing the bot said, without cues. Empty when it has said nothing.

        Returns
        -------
        ShadowTurn
            Its ``watch`` runs while the turn is heard, and ``finish`` ends it.
        """
        return ShadowTurn(self, reply)

    def ask(self, coroutine: Awaitable[None]) -> None:
        """Run one judge's question in the background, kept until it answers."""
        task = asyncio.ensure_future(coroutine)
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def aclose(self) -> None:
        """Wait a little for answers still on their way, then close the HTTP client."""
        if self._pending:
            _done, late = await asyncio.wait(set(self._pending), timeout=_CLOSE_WAIT_S)
            for task in late:
                task.cancel()
            if late:
                await asyncio.gather(*late, return_exceptions=True)
        if self._client is not None:
            await self._client.aclose()


@dataclass(slots=True)
class _Pause:
    number: int
    voice_at: float
    words: str


class ShadowTurn:
    """One turn's pauses: each is judged as it happens, and scored when the turn ends."""

    def __init__(self, owner: ShadowJudges, reply: str) -> None:
        self._owner = owner
        self._reply: str = reply
        # A letter first, so the log never reads the id as a number.
        self.id: str = "t" + secrets.token_hex(4)
        self.pauses: list[_Pause] = []
        self._frames: collections.deque[FrameCues] = collections.deque(maxlen=_PROSODY_FRAMES)
        self._pcm = bytearray()  # the last 8 s heard, for the smart-turn judge

    def hear(self, frame: bytes, voiced: bool, at: float) -> None:
        """Take one frame sent to the recogniser, for the audio judges. Cheap when they are off.

        Parameters
        ----------
        frame : bytes
            The 16-bit PCM frame.
        voiced : bool
            Whether it was speech.
        at : float
            When it was captured, on the owner's clock.
        """
        if self._owner.audio_judge is not None:
            self._pcm += frame
            if len(self._pcm) > _SMART_TURN_BYTES + BYTES_PER_S:
                del self._pcm[: len(self._pcm) - _SMART_TURN_BYTES]
        baseline = self._owner.baseline
        if baseline is None:
            return
        cues = frame_cues(frame, voiced, at)
        baseline.add(cues)
        self._frames.append(cues)

    async def watch(
        self,
        words: Callable[[], str],
        last_voice: Callable[[], float],
        caught_up: Callable[[], bool] = lambda: True,
    ) -> None:
        """Ask the judges at every pause until cancelled.

        Parameters
        ----------
        words : Callable
            The words heard so far.
        last_voice : Callable
            When the last voiced frame was heard, on the owner's clock; 0 before any.
        caught_up : Callable, optional
            Whether every frame the mic captured has been read. While frames wait unread,
            one of them may be voiced, so ``last_voice`` is not yet the last and no pause is
            judged.
        """
        owner = self._owner
        while True:
            await asyncio.sleep(_POLL_S)
            if not caught_up():
                continue
            voice_at = last_voice()
            text = words().strip()
            if not voice_at or not text:
                continue
            if self.pauses and self.pauses[-1].voice_at == voice_at:
                continue  # this pause is judged already
            silence = owner.clock() - voice_at
            if silence < owner.pause_s:
                continue
            pause = _Pause(len(self.pauses) + 1, voice_at, text)
            self.pauses.append(pause)
            for judge in owner.judges:
                owner.ask(self._ask(judge, pause, silence))
            if owner.baseline is not None:
                self._ask_prosody(owner.baseline, pause, silence)
            if owner.audio_judge is not None:
                pcm = bytes(self._pcm[-_SMART_TURN_BYTES:])
                owner.ask(self._ask(_AudioJudge(owner.audio_judge, pcm), pause, silence))

    def _ask_prosody(self, baseline: ProsodyBaseline, pause: _Pause, silence: float) -> None:
        began = self._owner.clock()
        tag = f"{self.id}.{pause.number}"
        verdict = judge_prosody(self._frames, pause.voice_at, baseline)
        judge_ms = (self._owner.clock() - began) * 1000
        if verdict is None:
            # Too little of the speaker's voice heard yet to compare with.
            debug(
                "shadow.judge pause={} judge=prosody error=WarmingUp judge_ms={:.0f}",
                tag,
                judge_ms,
            )
            return
        debug(
            "shadow.prosody pause={} loud_z={} fade_db_s={} pitch_z={} move_st_s={} cues={}/{}",
            tag,
            _rounded(verdict.loud_z),
            _rounded(verdict.fade_db_s),
            _rounded(verdict.pitch_z),
            _rounded(verdict.move_st_s),
            verdict.present,
            verdict.measured,
        )
        debug(
            "shadow.judge pause={} judge=prosody p_done={:.3f} judge_ms={:.0f} silence_ms={:.0f} words={}",
            tag,
            verdict.p_done,
            judge_ms,
            silence * 1000,
            len(pause.words.split()),
        )

    async def _ask(self, judge: _Judge, pause: _Pause, silence: float) -> None:
        began = self._owner.clock()
        tag = f"{self.id}.{pause.number}"
        try:
            p = await asyncio.wait_for(judge(self._reply, pause.words), _JUDGE_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - a judge that fails is logged and the trial goes on
            debug(
                "shadow.judge pause={} judge={} error={} judge_ms={:.0f}",
                tag,
                judge.name,
                type(exc).__name__,
                (self._owner.clock() - began) * 1000,
            )
            return
        debug(
            "shadow.judge pause={} judge={} p_done={:.3f} judge_ms={:.0f} silence_ms={:.0f} words={}",
            tag,
            judge.name,
            p,
            (self._owner.clock() - began) * 1000,
            silence * 1000,
            len(pause.words.split()),
        )

    def finish(self, ended_by: str, last_voice: float) -> None:
        """Score each pause now that the turn is over, and log it.

        Parameters
        ----------
        ended_by : str
            ``fish`` when the recogniser ended the turn, ``local`` when the silence limit or
            a wrap-up did. Any other end (stopped, noise, an error) logs nothing: there is no
            end to compare the pauses with.
        last_voice : float
            The last voiced frame of the whole turn, on the owner's clock.
        """
        if ended_by not in ("fish", "local") or not self.pauses:
            return
        now = self._owner.clock()
        for pause in self.pauses:
            debug(
                "shadow.pause pause={}.{} done={} voice_to_end_ms={:.0f} ended_by={}",
                self.id,
                pause.number,
                pause.voice_at == last_voice,
                (now - pause.voice_at) * 1000,
                ended_by,
            )


def _rounded(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


@contextlib.asynccontextmanager
async def watching(
    shadow: ShadowTurn | None,
    words: Callable[[], str],
    last_voice: Callable[[], float],
    caught_up: Callable[[], bool],
) -> AsyncGenerator[None]:
    """Run ``shadow.watch`` for the body of the block, when there is a shadow turn."""
    if shadow is None:
        yield
        return
    task = asyncio.create_task(shadow.watch(words, last_voice, caught_up), name="shadow-watch")
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
