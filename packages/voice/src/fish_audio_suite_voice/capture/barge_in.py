"""Barge-in gate: stop a reply when the user talks over it.

After the bleed delay the gate reads the session mic and counts frames that are both
over an adaptive floor and voiced by the voice detector. Enough of them in a row stop
the reply, and the frames that did it are kept for the next listen.

With a judge (``BargeTune.judge="fish"``) every frame also goes to Fish's realtime recogniser,
and a trip waits for its word: an acknowledgement such as "mm-hmm" lets the reply go on, the
user taking the turn stops it, and no verdict within ``BargeTune.judge_wait_s`` lets it go
on too, since a sound with no words in it (typing, a knock) is not someone taking the turn.
Fish sometimes drafts words and still gives no verdict: when the wait ends with at least
``_STOP_WORDS`` words in its draft that are not fillers or acknowledgements, the reply stops.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from fish_audio_suite_kit import is_asr_hallucination, is_backchannel, is_cjk, is_filler
from fish_audio_suite_voice.asr.result import BargeIn
from fish_audio_suite_voice.asr.turn_stream import BargeJudge, split_sound_tags
from fish_audio_suite_voice.capture.aec import EchoCanceller
from fish_audio_suite_voice.capture.mic import Mic
from fish_audio_suite_voice.capture.pcm import FRAME_MS, LISTEN_HEARTBEAT_FRAMES, turn_audio
from fish_audio_suite_voice.capture.scoring import FrameScorer
from fish_audio_suite_voice.capture.vad import open_vad
from fish_audio_suite_voice.config.tune import (
    IMPULSE_NOW_RATIO,
    IMPULSE_PEAK_RATIO,
    BargeTune,
    ListenTune,
)
from fish_audio_suite_voice.logutil.debug import debug, heartbeat_due, trace, warn
from fish_audio_suite_voice.session.cancel import any_of, never
from fish_audio_suite_voice.session.events import EVENTS, BargedIn

__all__ = [
    "BARGE_MISS_DECAY_FRAMES",
    "BargeGate",
    "barge_rms_need",
    "spoken_words",
]

# Unvoiced frames in a row that take one hit back, so a short pause between words does
# not reset the count.
BARGE_MISS_DECAY_FRAMES: Final = 3
# How much of the loudest recent frame is left after each frame (30 ms), for telling a
# knock's ring-down from speech. At 0.9 a peak far over the need still marks a knock 12
# frames on.
_PEAK_FADE: Final = 0.9
# Frames (about 600 ms) kept from before the speech that trips the gate, on top of the
# frames it counts, so the first words of an interruption reach speech recognition.
BARGE_PREROLL_FRAMES: Final = 20
# Most frames (about 5 s) one counted run of speech can span, missed frames included,
# before the ring stops holding its start.
_MAX_RUN_FRAMES: Final = 167
# Words, not counting fillers and acknowledgements, that Fish must have drafted when its wait
# ends with no verdict for the reply to stop. One word alone ("stop") may be a misheard
# cough; "hold on" or "no, stop" are two.
_STOP_WORDS: Final = 2


@dataclass(slots=True)
class _Run:
    """The loud frames heard over one reply, and how loud the loudest was lately.

    ``peak`` follows the loudest frame and fades by ``_PEAK_FADE`` each frame after it. A
    knock on the mic rings loud for about eight frames, as many as a trip needs, but each
    one quieter: it never comes back to half of its own fading peak. Speech that loud
    keeps lifting the peak, so it trips as soon as a frame is near it again.
    """

    hit: int = 0
    miss: int = 0
    peak: float = 0.0

    def step(self, *, voiced: bool, rms: float, need: float, far: bool, want: int) -> bool:
        self.peak *= _PEAK_FADE
        if not voiced:
            self.miss += 1
            if self.miss >= BARGE_MISS_DECAY_FRAMES and self.hit:
                trace(
                    "barge.decay hit={hit} rms={rms:.0f} need={need:.0f} far={far}",
                    hit=self.hit,
                    rms=rms,
                    need=need,
                    far=far,
                )
                self.hit, self.miss = self.hit - 1, 0
            return False
        self.miss = 0
        self.hit += 1
        self.peak = max(self.peak, rms)
        debug("barge.hit {hit}/{want} rms={rms:.0f}", hit=self.hit, want=want, rms=rms)
        if self.hit < want:
            return False
        if self.peak >= need * IMPULSE_PEAK_RATIO and rms < self.peak * IMPULSE_NOW_RATIO:
            debug("barge.knock rms={rms:.0f} peak={peak:.0f}", rms=rms, peak=self.peak)
            return False
        debug("barge.interrupt rms={rms:.0f} hits={hit}", rms=rms, hit=self.hit)
        return True


def barge_rms_need(
    min_rms: float,
    *,
    far_playing: bool,
    playing_gain: float,
    aec_on: bool = False,
) -> float:
    """Raise the barge floor only when speaker bleed is still in the mic.

    With echo cancellation on, the far-end is already subtracted, so raising the floor
    on the cleaned mic would also block real speech. ``playing_gain`` is at least 1
    (``BargeTune`` checks it).
    """
    if far_playing and not aec_on:
        return min_rms * playing_gain
    return min_rms


def _barge_heartbeat(
    *,
    idle_frames: int,
    rms: float,
    need: float,
    far: bool,
    hit: int,
    aec_on: bool,
) -> None:
    if not heartbeat_due(idle_frames, LISTEN_HEARTBEAT_FRAMES):
        return
    trace(
        "barge.mic rms={rms:.0f} need={need:.0f} far={far} hit={hit} aec={aec}",
        rms=rms,
        need=need,
        far=far,
        hit=hit,
        aec=aec_on,
    )


# Where one clause of a draft ends: a sentence or clause stop, Latin or CJK.
_CLAUSE_BREAK: Final = re.compile(r"[.,!?;:\u2026\u3002\uff0c\uff01\uff1f\u3001]+")


def spoken_words(text: str) -> int:
    """Count the words in ``text`` that are not fillers, acknowledgements or sounds.

    Parameters
    ----------
    text : str
        A recogniser's draft.

    Returns
    -------
    int
        How many words were said to be heard: 0 for "mm-hmm" or "uh, yeah", for sound
        tags such as ``[laughs]``, and for a caption a recogniser makes up from noise.
        Two CJK characters count as one word, since CJK is written without spaces.

    Examples
    --------
    >>> spoken_words("Wait, stop, stop.")
    3
    >>> spoken_words("Mm-hmm, yeah. Uh huh.")
    0
    >>> spoken_words("um no")
    1
    >>> spoken_words("[laughs] [sighs]"), spoken_words("[laughter] stop")
    (0, 1)
    >>> spoken_words("Thank you for watching")
    0
    >>> spoken_words("等一下")
    1
    >>> spoken_words("Mm hm. Mm hm."), spoken_words("Stop \u2026"), spoken_words("Hold on.")
    (0, 1, 2)
    """
    said, _ = split_sound_tags(text)
    if not said or is_asr_hallucination(said) or is_backchannel(said) or is_filler(said):
        return 0
    # An acknowledgement can be two tokens ("mm hm"), so each clause is checked whole first.
    clauses = (c for c in _CLAUSE_BREAK.split(said) if not (is_backchannel(c) or is_filler(c)))
    words = [word.strip(".,!?;:\"'()") for clause in clauses for word in clause.split()]
    return sum(
        max(1, sum(map(is_cjk, word)) // 2)
        for word in words
        if any(ch.isalnum() for ch in word) and not is_backchannel(word) and not is_filler(word)
    )


def _drafted_enough(judge: BargeJudge, within_s: float, judging_since: float) -> bool:
    """Whether Fish drafted enough words of the speech, though it gave no verdict."""
    count = spoken_words(judge.words(within_s))
    if count < _STOP_WORDS:
        return False
    debug(
        "barge.judged words={} with no verdict after {:.0f}ms, the reply stops",
        count,
        _since_ms(judging_since),
    )
    return True


def _no_duck(_lowered: bool) -> None:
    return None


class BargeGate:
    """Interrupt TTS when the mic hears speech over the floor for enough frames.

    Parameters
    ----------
    mic : Mic
        The session's mic. Its echo canceller is shared with the playback sink so
        the far-end reference is the audio that sink played.
    tune : BargeTune or None, optional
        Gate settings. None uses the defaults. For one gate's own values, pass
        ``dataclasses.replace(tune, ...)``.
    listen : ListenTune or None, optional
        Supplies the voice detector and its strictness. Barge-in uses listen's, so it
        never rejects speech that listen would accept. None uses the defaults.
    muted : Callable or None, optional
        Says whether the user has muted the mic. A reply that starts muted is not
        watched, and muting during a reply ends the watch without interrupting it.
        Unmuting does not restart a watch that ended.
    judge : BargeJudge or None, optional
        Hears every watched frame and says what speech over the reply was, after a trip.
        None (the default) stops the reply at the trip.
    duck : Callable or None, optional
        Called with True when a trip waits for the judge, so the reply can play quieter
        while it decides, and with False when the reply goes on at full volume again.
        Unused without a judge, since the reply then stops at the trip.
    playing : Callable or None, optional
        Says whether the reply's own audio is playing, as the sink marks it
        (``ReplyMark.playing``). None falls back to activity on the echo canceller's
        far-end tap, which also counts any other sound sent to the speaker.

    Notes
    -----
    The bleed delay is ``BargeTune.aec_bleed_delay_s`` when echo cancellation is loaded and
    ``BargeTune.bleed_delay_s`` otherwise, so the speaker's own voice is not taken for
    the user. The floor follows the room: it is the quiet-percentile of recent frames,
    never below ``min_rms``. It is multiplied by ``playing_gain`` while the reply plays
    (``playing``, not activity on the far-end tap), only when AEC3 is not running. A frame counts only when it is over the floor and the
    voice detector calls it speech; the detector is asked only about frames over the
    floor (see ``capture.scoring.FrameScorer``). A trip keeps the run of speech it counted, missed
    frames included, plus ``BARGE_PREROLL_FRAMES`` (600 ms) from before it, and the mic
    position after them; the next listen starts from that clip, reads on from that position,
    and skips the post-reply cooldown. Three missed frames in a row take one hit back, so a
    short gap does not reset the phrase. With a judge, the frames heard while it decides are
    kept too, after those.
    """

    def __init__(
        self,
        *,
        mic: Mic,
        tune: BargeTune | None = None,
        listen: ListenTune | None = None,
        muted: Callable[[], bool] | None = None,
        judge: BargeJudge | None = None,
        duck: Callable[[bool], None] | None = None,
        playing: Callable[[], bool] | None = None,
    ) -> None:
        self.mic: Mic = mic
        self._duck: Callable[[bool], None] = duck or _no_duck
        self.tune: BargeTune = tune or BargeTune()
        self.aec: EchoCanceller = self.mic.aec
        self._playing: Callable[[], bool] = playing or self.aec.far_end_playing
        self._heard: deque[bytes] = deque(maxlen=BARGE_PREROLL_FRAMES + _MAX_RUN_FRAMES)
        self.captured: bytes = b""
        # The same speech as turn detection hears it (``capture.pcm.turn_audio``), when the
        # mic keeps that version.
        self.captured_turn_audio: bytes = b""
        # The mic position just after the frame that tripped the gate.
        self.resume_at: int | None = None
        self.failure: Exception | None = None
        self._muted: Callable[[], bool] = muted or never
        self._listen: ListenTune = listen or ListenTune()
        self._judge: BargeJudge | None = judge
        self._judge_frames: int = math.ceil(self.tune.judge_wait_s * 1000 / FRAME_MS)

    def clip(self) -> BargeIn | None:
        """Return the speech that tripped the gate, for the next listen to start from.

        Returns
        -------
        BargeIn or None
            The kept frames, the mic position after them and the loudness floor this gate
            started from (``BargeTune.min_rms``). None when the gate did not trip.
        """
        if not self.captured:
            return None
        return BargeIn(self.captured, self.resume_at, self.tune.min_rms, self.captured_turn_audio)

    def _bleed_wait(self) -> float:
        # AEC3 takes the speaker out of the mic, so the watch can start sooner with it.
        if self.aec.available():
            return self.tune.aec_bleed_delay_s
        return self.tune.bleed_delay_s

    def _off_for_this_reply(self, step: Callable[[], None]) -> None:
        try:
            step()
        except Exception as e:  # noqa: BLE001 - daemon-thread boundary, kept in self.failure and reported
            # A missing PortAudio, a dead device, or a processor or voice detector that
            # fails to load ends the watch. The reply goes on without barge-in, so the
            # user is told and the failure is kept for the thread that started the gate.
            self.failure = e
            warn(f"[barge-in] off for this reply: {e}")

    def watch(self, cancel: threading.Event) -> None:
        """Listen on the mic and set ``cancel`` after enough speech frames.

        Parameters
        ----------
        cancel : threading.Event
            Set by the caller to stop watching. Set here on a trip.
        """
        try:
            self._off_for_this_reply(lambda: self._watch(cancel))
        finally:
            # A watch that ends while the judge decides (the mic muted, a failure) must not
            # leave the rest of the reply quiet. A stopped reply has no rest to restore.
            if not cancel.is_set():
                self._duck(False)

    def _watch(self, cancel: threading.Event) -> None:
        scorer = FrameScorer(
            open_vad(self._listen.vad_engine, self._listen.vad_aggressiveness),
            self.tune.min_rms,
            "barge",
        )
        run = _Run()
        aec_on = self.aec.available()
        debug(
            "barge.arm after {delay}s bleed, {hits} loud frames of rms>={min_rms:.0f} interrupt, "
            "aec={aec}",
            delay=self._bleed_wait(),
            hits=self.tune.hit_frames,
            min_rms=self.tune.min_rms,
            aec="on" if aec_on else "off",
        )
        # The ring still holds audio from before the bleed delay. Keep only
        # what is about to reach the mic.
        self.aec.align()
        start = self.mic.position
        judge = self._judge
        waiting: list[bytes] | None = None  # the kept speech, while the judge decides
        judging_since = 0.0  # time.perf_counter when the judge started deciding
        waited = 0  # frames since the trip
        run_start = 0  # the frame the speech that is counted began on
        for idle_frames, frame in enumerate(
            self.mic.frames(any_of(cancel, self._muted), since=start),
            start=1,
        ):
            far = self._playing()
            need = barge_rms_need(
                scorer.floor, far_playing=far, playing_gain=self.tune.playing_gain, aec_on=aec_on
            )
            heard = scorer.score(frame, detect_from=need)
            scorer.meter(heard.rms, need)
            _barge_heartbeat(
                idle_frames=idle_frames,
                rms=heard.rms,
                need=need,
                far=far,
                hit=run.hit,
                aec_on=aec_on,
            )
            if judge is not None:
                judge.hear(turn_audio(frame))
            self._heard.append(frame)
            if waiting is None:
                was = run.hit
                tripped = run.step(
                    voiced=heard.voiced,
                    rms=heard.rms,
                    need=need,
                    far=far,
                    want=self.tune.hit_frames,
                )
                if was == 0 and run.hit:
                    run_start = idle_frames
                if not tripped:
                    continue
                if judge is None:
                    self._trip(cancel, self._kept(idle_frames - run_start + 1), start + idle_frames)
                    return
                debug("barge.judge waiting up to {}s for Fish", self.tune.judge_wait_s)
                self._duck(True)
                waiting, waited = self._kept(idle_frames - run_start + 1), 0
                judging_since = time.perf_counter()
            elif judge is not None:
                waiting.append(frame)
                waited += 1
            else:  # only a judge waits, so this is never reached
                continue
            # Only a verdict on the speech that tripped the gate counts, not one on earlier speech.
            verdict = judge.take(within_s := (idle_frames - run_start + 1) * FRAME_MS / 1000)
            if verdict == "turn":
                debug("barge.judged turn after {:.0f}ms", _since_ms(judging_since))
                self._trip(cancel, waiting, start + idle_frames)
                return
            if (
                verdict is None
                and waited >= self._judge_frames
                # Only a draft sent since the trip, so one late draft of earlier speech
                # that went back to the reply cannot stop it now.
                and _drafted_enough(
                    judge, min(within_s, _since_ms(judging_since) / 1000), judging_since
                )
            ):
                self._trip(cancel, waiting, start + idle_frames)
                return
            if verdict == "backchannel" or waited >= self._judge_frames:
                # Silence from Fish means no words: a keyboard, a knock or a cough. Someone
                # who goes on talking trips the gate again, and Fish says it is their turn.
                why = "an acknowledgement" if verdict else "no word in time"
                debug(
                    "barge.go_on Fish heard {} after {:.0f}ms, the reply goes on",
                    why,
                    _since_ms(judging_since),
                )
                self._duck(False)
                run = _Run()
                self._heard.clear()
                waiting = None

    def _kept(self, run_frames: int) -> list[bytes]:
        """Return the counted run of speech, gaps included, and the pre-roll before it."""
        return list(self._heard)[-(run_frames + BARGE_PREROLL_FRAMES) :]

    def _trip(self, cancel: threading.Event, frames: list[bytes], resume_at: int) -> None:
        """Keep the speech for the next listen and stop the reply."""
        captured = b"".join(frames)
        heard = b"".join(turn_audio(frame) for frame in frames)
        # Empty when the mic keeps one version only, so the clip stays as it was.
        self.captured_turn_audio = b"" if heard == captured else heard
        self.resume_at = resume_at
        # Last, so a reader that sees the speech also sees its turn audio and resume point.
        self.captured = captured
        self.aec.clear()
        debug("barge.keep bytes={}", len(captured))
        EVENTS.emit(BargedIn())
        cancel.set()

    def start_after_bleed(self, cancel: threading.Event) -> threading.Thread:
        """Sleep out speaker bleed, then start ``watch`` unless already cancelled.

        Parameters
        ----------
        cancel : threading.Event
            Ends the sleep and the watch.

        Returns
        -------
        threading.Thread
            The started daemon thread.
        """

        def _bleed_then_watch() -> None:
            if self._muted():  # no need to wait out the bleed to find out
                debug("barge.muted the mic is muted, so there is no barge-in watch")
                return
            delay = self._bleed_wait()
            trace("barge.bleed sleep_s={}", delay)
            if self._muted():
                debug("barge.muted the mic is muted, so there is no barge-in watch")
                return
            # Wait on cancel, not sleep(), so a reply that ends during the bleed
            # starts no watch and the thread ends at once.
            if cancel.wait(timeout=delay):
                debug("barge.bleed skipped (already cancelled)")
                return
            self.watch(cancel)

        thread = threading.Thread(
            target=self._off_for_this_reply, args=(_bleed_then_watch,), daemon=True
        )
        thread.start()
        return thread


def _since_ms(began: float) -> float:
    return (time.perf_counter() - began) * 1000
