"""How a reply's cues are shaped for one TTS model, and the one call that shapes it.

A caller builds one ``CueStyle`` from the model and its settings, then shapes every reply,
whole or streamed, with it. The order of the steps and which flags each one takes live
here, so the proxy, the voice app and a stream cannot run them differently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from fish_audio_suite_kit.tts.cues import cap_cue_runs, normalize_cues
from fish_audio_suite_kit.tts.dialogue import extract_quoted_speech
from fish_audio_suite_kit.tts.scrub_tts import scrub_tts
from fish_audio_suite_kit.tts.stream_holds import tts_hold_at
from fish_audio_suite_kit.types.catalog import takes_directions, takes_paired_tags

__all__ = [
    "CueMode",
    "CueStyle",
]

CueMode = Literal["official", "free", "directed"]


@dataclass(frozen=True, slots=True)
class CueStyle:
    """How cues are shaped before Fish reads a reply.

    Attributes
    ----------
    mode : {"official", "free", "directed"}
        ``official`` keeps only Fish's own cues, mapping any other cue to the nearest
        official one or removing it (``[smiling]`` becomes ``[happy]``). ``free`` keeps
        every cue as written, lowercased. ``directed`` is for a model directed in plain
        language (``drama-3``): directions and paired tags such as ``<whisper>`` go through
        as written. Default ``free``.
    lead : bool
        Rewrite a sentence-leading mood word (``Excited, hello``) into a cue. Default
        False, because the word also opens ordinary sentences (``Curious, isn't it?``).
        Always False for a directed model, whose reply is never rewritten.
    paired_tags : bool
        Keep tags such as ``<whisper>`` that the model reads around the words they change
        (``s3-pro``). A directed style keeps them whatever this says. Default False.

    Examples
    --------
    >>> style = CueStyle.for_model("s2.1-pro", official=True, lead=True)
    >>> style.shape("**Excited,** hi there. [smiling] Bye.")
    '[excited] hi there. [happy] Bye.'
    >>> CueStyle.for_model("drama-3", official=True, lead=False).mode
    'directed'
    """

    mode: CueMode = "free"
    lead: bool = False
    paired_tags: bool = False

    @classmethod
    def for_model(cls, model: str, *, official: bool, lead: bool) -> CueStyle:
        """Return the style a TTS model takes.

        Parameters
        ----------
        model : str
            Fish TTS model id, already resolved from any alias.
        official : bool
            Keep only Fish's own cues. Not used for a directed model.
        lead : bool
            Rewrite a sentence-leading mood word into a cue. Not used for a directed model.

        Returns
        -------
        CueStyle
            ``directed`` when the model takes plain-language directions, otherwise
            ``official`` or ``free``, with ``paired_tags`` on for a model that reads them.
        """
        if takes_directions(model):
            return cls("directed", paired_tags=True)
        mode = "official" if official else "free"
        return cls(mode, lead=lead, paired_tags=takes_paired_tags(model))

    @property
    def carries_mood(self) -> bool:
        """Whether a sentence sent without an emotion gets the last one (``MoodCarry``).

        A directed model reads each direction where it is written, so it gets none.
        """
        return self.mode != "directed"

    def shape(
        self,
        text: str,
        *,
        line_start: bool = True,
        continued: bool = False,
        before: str = "",
        after: str = "",
        sentence_start: bool = True,
        dialogue_only: bool = False,
    ) -> str:
        """Scrub ``text`` and shape its cues for this style: what Fish should read.

        Parameters
        ----------
        text : str
            A whole reply, or one stable chunk of a streamed one.
        line_start : bool, optional
            True when ``text`` begins a line. Default True.
        continued : bool, optional
            True when text was already sent before this chunk. Default False.
        before : str, optional
            Text already sent on this line before this chunk. Scrubbing reads its last
            two characters, and cue shaping reads it to tell whether a stop at the start of
            the chunk ends a sentence.
        after : str, optional
            Text still held after this chunk. Only its first character is read.
        sentence_start : bool, optional
            True when ``text`` starts a sentence, so a mood word there can be a lead.
            Default True. Only read when ``lead`` is on.
        dialogue_only : bool, optional
            Keep only quoted speech, dropping the narration around it. Default False.

        Returns
        -------
        str
            ``scrub_tts``, then ``extract_quoted_speech`` when ``dialogue_only``, then
            ``normalize_cues``, each with this style's flags, then ``cap_cue_runs``, which
            keeps at most ``MAX_CUE_RUN`` cues in a row, counting those that end ``before``.
            An edge space that scrub kept for a neighbour is still there.
        """
        directed = self.mode == "directed"
        paired_tags = directed or self.paired_tags
        cleaned = scrub_tts(
            text,
            line_start=line_start,
            continued=continued,
            before=before,
            after=after,
            paired_tags=paired_tags,
        )
        if dialogue_only:
            cleaned = extract_quoted_speech(cleaned)
        spoken = normalize_cues(
            cleaned,
            lead=self.lead,
            continued=not sentence_start,
            before=before,
            official=self.mode == "official",
            directed=directed,
            paired_tags=paired_tags,
        )
        spoken = cap_cue_runs(spoken, before=before)
        # Scrub keeps the gap a neighbour needs (a space, even one it decoded from
        # ``&#160;``, or the tab after a removed "*"), and cue shaping strips it. At the
        # start of a line there is no word before it to part.
        head = cleaned[: len(cleaned) - len(cleaned.lstrip())]
        tail = cleaned[len(cleaned.rstrip()) :]
        if head and not line_start and "\n" not in head and not spoken[:1].isspace():
            spoken = head + spoken
        if tail and "\n" not in tail and not spoken[-1:].isspace():
            spoken += tail
        return spoken

    def hold_at(
        self, text: str, *, line_start: bool, sentence_start: bool, before: str = ""
    ) -> int:
        """Return where a stream must keep buffering before ``shape`` can take the text.

        Parameters
        ----------
        text : str
            Unshaped chunk, including any unfinished span.
        line_start : bool
            True when this chunk begins a line.
        sentence_start : bool
            True when a mood word here can become a lead cue.
        before : str, optional
            Shaped text already accepted on this line. Default empty.

        Returns
        -------
        int
            ``tts_hold_at`` with this style's ``lead`` and mode: the start of the unfinished span,
            or ``len(text)`` when the chunk is stable.
        """
        return tts_hold_at(
            text,
            line_start=line_start,
            sentence_start=sentence_start,
            before=before,
            lead=self.lead,
            directed=self.mode == "directed",
        )
