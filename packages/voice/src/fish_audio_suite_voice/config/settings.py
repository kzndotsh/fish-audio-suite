"""Voice CLI settings from the process environment."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final, Literal, overload
from urllib.parse import urlsplit

from fish_audio_suite_kit import (
    DEFAULT_ASR_MODEL,
    FISH_ASR_MODEL_IDS,
    CueStyle,
    SuiteDefaults,
    is_insecure_fish_base,
    normalize_tts_model,
    strip_base,
)
from fish_audio_suite_voice.config.env import (
    IGNORED,
    FloatSetting,
    IntSetting,
    check_range,
    read_choice,
    read_first,
    read_flag,
    read_text,
    read_verbatim,
    read_word,
)
from fish_audio_suite_voice.config.playback_kind import DEFAULT_PLAYBACK, playback_key
from fish_audio_suite_voice.config.tune import (
    AecTune,
    BargeTune,
    ListenTune,
    ShadowTune,
    SttTune,
    TurnTune,
)
from fish_audio_suite_voice.llm.prompt import default_system_prompt
from fish_audio_suite_voice.llm.tune import LLM_BASE_ENV, LlmTune
from fish_audio_suite_voice.logutil.debug import warn
from fish_audio_suite_voice.tts.tune import RoomToneTune, TtsTune

__all__ = [
    "DEFAULT_CHAT_DIR",
    "DEFAULT_HISTORY_TURNS",
    "DEFAULT_REPEAT_WINDOW_S",
    "OUTPUT_LATENCIES",
    "TTS_CUE_MODES",
    "OutputLatency",
    "SinkLatency",
    "TtsCues",
    "VoiceCliConfig",
    "editor_from_env",
    "fish_problem",
    "load_config",
    "log_dir_from_env",
    "prompt_from_file",
    "sink_latency",
    "warn_if_insecure_base",
]

# User and assistant pairs the chat history keeps.
DEFAULT_HISTORY_TURNS: Final = 20
_HISTORY_TURNS_LO: Final = 1
# A fresh utterance cannot end sooner: the turn needs about 1.2 s of silence plus
# the minimum voiced time. A faster clip is mostly pre-roll or leftover audio.
DEFAULT_REPEAT_WINDOW_S: Final = 1.5
_REPEAT_WINDOW_LO_S: Final = 0.0
# How cues reach Fish: only its own (``official``), or every cue as written (``free``).
TtsCues = Literal["official", "free"]
TTS_CUE_MODES: Final[tuple[TtsCues, ...]] = ("official", "free")
# The sound card's playback buffer, and the two sizes a stream asks for.
OutputLatency = Literal["auto", "low", "high"]
SinkLatency = Literal["low", "high"]
OUTPUT_LATENCIES: Final[tuple[OutputLatency, ...]] = ("auto", "low", "high")
# Names that appear in a read and in a message.
_FISH_KEY_ENV: Final = "FISH_API_KEY"
_VOICE_ID_ENV: Final = "FISH_VOICE_ID"
_FISH_BASE_ENV: Final = "FISH_BASE"
_PROMPT_ENV: Final = "FISH_VOICE_SYSTEM_PROMPT"
_PROMPT_FILE_ENV: Final = "FISH_VOICE_SYSTEM_PROMPT_FILE"
# An unknown word for these keeps the default and says which words there are.
_USE_ONE_OF: Final = "fish-voice: ignoring {name}={value!r}, use {one_of}"
# Where chats are saved when neither FISH_VOICE_CHAT_DIR nor XDG_DATA_HOME is set. ``~`` is
# expanded where the folder is used, so nothing here reads the home directory.
DEFAULT_CHAT_DIR: Final = Path("~/.local/share/fish-audio-suite/chats")
_CHAT_DIR_UNDER_DATA: Final = Path("fish-audio-suite", "chats")
# Read by ``load_config`` and checked by ``VoiceCliConfig`` with the same range.
_HISTORY_TURNS = IntSetting("FISH_VOICE_HISTORY_TURNS", DEFAULT_HISTORY_TURNS, lo=_HISTORY_TURNS_LO)
# Unset, every reply the model is sent keeps its cues.
_HISTORY_CUE_TURNS_ENV: Final = "FISH_VOICE_HISTORY_CUE_TURNS"
# The log's process lines: seconds between CPU, memory and loop-lag samples, and how long
# a stuck loop waits before every stack is dumped.
DEFAULT_RESOURCE_LOG_S: Final = 5.0
DEFAULT_HANG_DUMP_S: Final = 10.0
_RESOURCE_LOG = FloatSetting("FISH_VOICE_LOG_RESOURCES_S", DEFAULT_RESOURCE_LOG_S, lo=0.0)
_HANG_DUMP = FloatSetting("FISH_VOICE_HANG_DUMP_S", DEFAULT_HANG_DUMP_S, lo=0.0)
_REPEAT_WINDOW = FloatSetting(
    "FISH_VOICE_REPEAT_WINDOW", DEFAULT_REPEAT_WINDOW_S, lo=_REPEAT_WINDOW_LO_S
)


@dataclass(frozen=True, slots=True)
class VoiceCliConfig:
    """Duplex settings read from the process environment. No YAML.

    Attributes
    ----------
    tts : TtsTune
        What Fish is asked to speak with, and the fade and level applied before the sink.
    room_tone : RoomToneTune
        The quiet bed of room sound under the call, on the speaker sink only.
    llm : LlmTune
        Chat backend and request settings.
    listen : ListenTune
        The voice detector, its strictness, and the limits of one utterance.
    barge : BargeTune
        Barge-in gate and the pauses around a reply.
    aec : AecTune
        Mic cleanup: echo cancellation, automatic gain and noise suppression.
    stt : SttTune
        Which speech recognition hears the user.
    turn : TurnTune
        The end-of-turn check on the Fish path. Off by default.
    shadow : ShadowTune
        The shadow end-of-turn trial on the streaming path: judges whose answers are only
        logged. Off by default.
    prompt : str
        The system prompt.
    hear_tone : bool
        Keep the tone Fish ASR hears in the voice (``[laughter]``) and give the model a short
        note about it for that turn. Experimental, and off by default.
    show_cues : bool
        Show each reply's cues and tags (``[warm]``, ``<whisper>``, ``<break>``) in the
        full-screen app's chat, styled apart from the words. Off by default.
    history_turns : int
        User and assistant pairs kept in the chat history.
    history_cue_turns : int or None
        How many of the latest replies the model is sent with their cues. Older ones are
        sent without. None keeps the cues in every reply.
    repeat_window_s : float
        A transcript equal to the previous line is dropped only when it ends
        within this many seconds of the mic opening. 0 never drops a repeat.
    mood_lead : bool
        Rewrite a sentence-leading mood word into a ``[cue]``.
    tts_cues : {"official", "free"}
        ``"official"`` keeps only Fish's own cues and maps or removes the rest (a voice may act
        out ``[smiling]`` as a hum). ``"free"`` sends every cue the model writes as written.
    stream_tts : bool
        Speak the reply while the model is still writing it. On by default.
    drop_narration : bool
        Drop stage-direction lines such as ``She smiles.`` before TTS.
    output_latency : {"auto", "low", "high"}
        The sound card's playback buffer: ``"low"`` or ``"high"`` (bigger, so a busy moment
        does not make it run dry and click). ``"auto"`` is decided by ``sink_latency`` when
        the session starts.
    chat_dir : Path or None
        The folder chats are saved in and ``--resume`` looks in. ``~`` is expanded where it
        is used. None, as in a config built in code, saves nothing.
    save_chats : bool
        Save each chat to ``chat_dir``. Off, ``--resume`` still reads from it.
    resource_log_s : float
        Seconds between the log's CPU, memory, loop-lag and GC lines. 0 turns them off.
    hang_dump_s : float
        With a log file, how long the event loop may be stuck before every thread's stack
        is written beside it. 0 turns the watchdog off.
    asyncio_debug : bool
        Log each callback that holds the event loop over 50 ms. Off by default: it is slow.

    Notes
    -----
    ``fish_api_key`` and ``fish_voice_id`` are empty unless the env sets them.
    The tune objects are read once here and passed down, so nothing below
    this layer reads the environment. Process env wins over ``--env-file``.
    """

    fish_api_key: str = field(repr=False)
    fish_base: str
    fish_voice_id: str
    fish_asr_language: str
    tts_model: str
    playback: str
    prompt: str
    device: str | None
    output_latency: OutputLatency = "auto"
    asr_model: str = DEFAULT_ASR_MODEL
    tts: TtsTune = field(default_factory=TtsTune)
    room_tone: RoomToneTune = field(default_factory=RoomToneTune)
    llm: LlmTune = field(default_factory=LlmTune)
    listen: ListenTune = field(default_factory=ListenTune)
    barge: BargeTune = field(default_factory=BargeTune)
    aec: AecTune = field(default_factory=AecTune)
    stt: SttTune = field(default_factory=SttTune)
    turn: TurnTune = field(default_factory=TurnTune)
    shadow: ShadowTune = field(default_factory=ShadowTune)
    hear_tone: bool = False
    show_cues: bool = False
    history_turns: int = DEFAULT_HISTORY_TURNS
    history_cue_turns: int | None = None
    repeat_window_s: float = DEFAULT_REPEAT_WINDOW_S
    mood_lead: bool = False
    tts_cues: TtsCues = "official"
    drop_narration: bool = False
    stream_tts: bool = True
    chat_dir: Path | None = None
    save_chats: bool = True
    resource_log_s: float = DEFAULT_RESOURCE_LOG_S
    hang_dump_s: float = DEFAULT_HANG_DUMP_S
    asyncio_debug: bool = False

    def __post_init__(self) -> None:
        """Reject a history or repeat window ``load_config`` would not give.

        Raises
        ------
        ValueError
            When ``history_turns`` is under 1, ``history_cue_turns`` or ``repeat_window_s``
            is negative.
        """
        _HISTORY_TURNS.check("VoiceCliConfig.history_turns", self.history_turns)
        if self.history_cue_turns is not None:
            check_range("VoiceCliConfig.history_cue_turns", self.history_cue_turns, lo=0)
        _REPEAT_WINDOW.check("VoiceCliConfig.repeat_window_s", self.repeat_window_s)

    @property
    def cue_style(self) -> CueStyle:
        """Return how cues are shaped for ``tts_model``, from ``tts_cues`` and ``mood_lead``.

        The speaker and the reply both take it from here, so they shape alike.
        """
        return CueStyle.for_model(
            self.tts_model, official=self.tts_cues == "official", lead=self.mood_lead
        )


def sink_latency(output_latency: OutputLatency, *, full_screen: bool) -> SinkLatency:
    """Return the buffer size the playback stream asks for. This alone decides ``auto``.

    Parameters
    ----------
    output_latency : {"auto", "low", "high"}
        The setting, ``VoiceCliConfig.output_latency``.
    full_screen : bool
        Whether the session runs in the full-screen app.

    Returns
    -------
    {"low", "high"}
        The setting, or for ``auto``: ``high`` in the full-screen app and ``low`` otherwise.
    """
    if output_latency != "auto":
        return output_latency
    # The screen is busy drawing, so a bigger buffer rides it out.
    return "high" if full_screen else "low"


def fish_problem(c: VoiceCliConfig) -> str | None:
    """Say which Fish setting a session cannot start without.

    Parameters
    ----------
    c : VoiceCliConfig
        The settings.

    Returns
    -------
    str or None
        ``FISH_API_KEY missing`` or ``FISH_VOICE_ID missing``, or None when both are set.
    """
    if not c.fish_api_key:
        return f"{_FISH_KEY_ENV} missing"
    if not c.fish_voice_id:
        return f"{_VOICE_ID_ENV} missing"
    return None


def _base_host(base: str) -> str:
    # Only the hostname is safe to print. A base can carry user:password@ or a
    # query string with a credential.
    try:
        return urlsplit(base).hostname or "unknown"
    except ValueError:
        return "unknown"


def warn_if_insecure_base(c: VoiceCliConfig) -> bool:
    """Warn when an API key would travel over plain http to a non-loopback host.

    Parameters
    ----------
    c : VoiceCliConfig
        The settings built by ``load_config``.

    Returns
    -------
    bool
        True when at least one warning was printed. Self-hosting over http on a
        LAN is legitimate, so this only warns and never stops the run.
    """
    warned = False
    if c.fish_api_key and is_insecure_fish_base(c.fish_base):
        warn(
            f"[fish] {_FISH_BASE_ENV} host {_base_host(c.fish_base)} is plain http, so "
            f"{_FISH_KEY_ENV} is sent unencrypted. Use https unless this host is on a network "
            "you trust."
        )
        warned = True
    if c.llm.api_key and is_insecure_fish_base(c.llm.base):
        warn(
            f"[llm] {LLM_BASE_ENV} host {_base_host(c.llm.base)} is plain http, so the LLM key "
            "is sent unencrypted. Use https unless this host is on a network you trust."
        )
        warned = True
    return warned


def log_dir_from_env() -> str:
    """Read ``FISH_VOICE_LOG_DIR``: a folder to write a complete log of each run to, or empty.

    Returns
    -------
    str
        The folder, or ``""``.
    """
    return read_text("FISH_VOICE_LOG_DIR")


def editor_from_env() -> str:
    """Read the editor the full-screen app hands a line to: ``VISUAL``, then ``EDITOR``.

    Returns
    -------
    str
        The command, which may carry arguments (``code --wait``), or ``vi`` when neither is
        set.
    """
    return read_first("VISUAL", "EDITOR") or "vi"


def _barge(stt: SttTune) -> BargeTune:
    """Read ``BargeTune``, keeping the Fish judge only with Fish's realtime recogniser."""
    barge = BargeTune.from_env()
    if barge.judge == "fish" and stt.provider != "fish-realtime":
        warn(
            "fish-voice: FISH_VOICE_BARGE_JUDGE=fish needs FISH_VOICE_STT=fish-realtime, "
            "using local"
        )
        barge = replace(barge, judge="local")
    return barge


def load_config() -> VoiceCliConfig:
    """Read ``VoiceCliConfig`` from the current process environment.

    Returns
    -------
    VoiceCliConfig
        Each tune from its ``from_env``, and the settings only the CLI uses. A missing key
        keeps the ``SuiteDefaults`` value. Call this after dotenv loading; an earlier call
        will not see those keys.

    Notes
    -----
    ``FISH_API_KEY`` is read as text, so a blank value stays blank instead of falling back
    to a default key. There is no default voice id.
    """
    d = SuiteDefaults()
    tts_model = normalize_tts_model(read_word("FISH_TTS_MODEL", d.tts_model))
    # Read first, so its warnings come before the tunes'.
    prompt = _system_prompt(tts_model)
    return VoiceCliConfig(
        fish_api_key=read_text(_FISH_KEY_ENV),
        fish_base=strip_base(read_word(_FISH_BASE_ENV, d.fish_base)) or strip_base(d.fish_base),
        fish_voice_id=read_text(_VOICE_ID_ENV),
        fish_asr_language=read_text("FISH_ASR_LANGUAGE", d.asr_language),
        tts_model=tts_model,
        tts=TtsTune.from_env(),
        room_tone=RoomToneTune.from_env(),
        playback=playback_key(read_word("FISH_VOICE_PLAYBACK", DEFAULT_PLAYBACK)),
        prompt=prompt,
        device=read_verbatim("FISH_VOICE_DEVICE"),
        output_latency=read_choice(
            "FISH_VOICE_OUTPUT_LATENCY", "auto", OUTPUT_LATENCIES, warning=_USE_ONE_OF
        ),
        # Silent, as the proxy is: an unknown id keeps the default, since anything Fish
        # does not list would fail every turn.
        asr_model=read_choice("FISH_ASR_MODEL", d.asr_model, FISH_ASR_MODEL_IDS, quiet=True),
        llm=LlmTune.from_env(),
        listen=ListenTune.from_env(),
        barge=_barge(stt := SttTune.from_env()),
        aec=AecTune.from_env(),
        stt=stt,
        turn=TurnTune.from_env(),
        shadow=ShadowTune.from_env(),
        hear_tone=read_flag("FISH_VOICE_HEAR_TONE", default=False),
        show_cues=read_flag("FISH_VOICE_SHOW_CUES", default=False),
        history_turns=_HISTORY_TURNS.read(),
        history_cue_turns=_history_cue_turns(),
        repeat_window_s=_REPEAT_WINDOW.read(),
        mood_lead=read_flag("FISH_TTS_MOOD_LEAD", default=False),
        tts_cues=read_choice("FISH_TTS_CUES", "official", TTS_CUE_MODES, warning=_USE_ONE_OF),
        drop_narration=read_flag("FISH_TTS_DROP_NARRATION", default=False),
        stream_tts=read_flag("FISH_VOICE_STREAM_TTS", default=True),
        chat_dir=_chat_dir(),
        save_chats=read_flag("FISH_VOICE_SAVE_CHATS", default=True),
        resource_log_s=_RESOURCE_LOG.read(),
        hang_dump_s=_HANG_DUMP.read(),
        asyncio_debug=read_flag("FISH_VOICE_ASYNCIO_DEBUG", default=False),
    )


def _chat_dir() -> Path:
    """Read where chats are saved: the setting, else under the XDG data folder."""
    chosen = read_text("FISH_VOICE_CHAT_DIR")
    if chosen:
        return Path(chosen)
    # The XDG spec says a relative XDG_DATA_HOME is ignored.
    data_home = read_text("XDG_DATA_HOME")
    if data_home and Path(data_home).is_absolute():
        return Path(data_home) / _CHAT_DIR_UNDER_DATA
    return DEFAULT_CHAT_DIR


def _history_cue_turns() -> int | None:
    """Read how many of the latest replies keep their cues, or None for all of them."""
    raw = read_text(_HISTORY_CUE_TURNS_ENV)
    if not raw:
        return None
    if raw.isascii() and raw.isdigit():
        return int(raw)
    warn(IGNORED.format(name=_HISTORY_CUE_TURNS_ENV, value=raw, default="the cues in every reply"))
    return None


# A character card is a few KB. This stops a wrong path (a log, a binary) from
# becoming the system prompt.
_PROMPT_FILE_MAX_BYTES: Final = 64 * 1024
# Where a character file asks for the default voice rules. ``{{default_prompt}}``, with
# optional spaces inside the braces.
_DEFAULT_SLOT: Final = re.compile(r"\{\{\s*default_prompt\s*\}\}")


def system_prompt_from_file(path: str, default: str) -> str | None:
    """Read a character file and combine it with the voice rules.

    Parameters
    ----------
    path : str
        File with the character or scene, in UTF-8. ``~`` is expanded and a
        relative path is read from the working directory.
    default : str
        The voice rules (cue tags, short spoken replies).

    Returns
    -------
    str or None
        When the file holds ``{{default_prompt}}``, the file text with every
        such slot replaced by ``default``, so the file decides where the voice
        rules go. Otherwise the file text, a blank line, then ``default``. None,
        after a warning, when the file is missing, too large, not UTF-8 or
        empty, so the caller can fall back to the default prompt.
    """
    file = Path(path).expanduser()
    if file.exists() and not file.is_file():
        # A directory, a FIFO or a device would block or never end when read.
        warn(f"fish-voice: prompt file {file} is not a regular file, ignoring it")
        return None
    try:
        # One byte past the limit is enough to tell a file is too big, and a
        # huge file is never read into memory.
        with file.open("rb") as handle:
            raw = handle.read(_PROMPT_FILE_MAX_BYTES + 1)
        if len(raw) > _PROMPT_FILE_MAX_BYTES:
            warn(
                f"fish-voice: prompt file {file} is over {_PROMPT_FILE_MAX_BYTES // 1024} KiB, ignoring it"
            )
            return None
        # A file saved on Windows may start with a UTF-8 BOM (utf-8-sig drops it) and ends its
        # lines with CRLF. The model gets neither.
        card = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").strip()
    except (OSError, UnicodeDecodeError) as exc:
        warn(f"fish-voice: cannot read prompt file {file}: {exc}")
        return None
    if not card:
        warn(f"fish-voice: prompt file {file} is empty, ignoring it")
        return None
    if _DEFAULT_SLOT.search(card):
        # A function, not a string: a backslash in ``default`` is not an escape.
        return _DEFAULT_SLOT.sub(lambda _: default, card)
    return f"{card}\n\n{default}"


@overload
def prompt_from_file(path: str, *, required: Literal[True], tts_model: str) -> str | None: ...
@overload
def prompt_from_file(path: str, *, required: Literal[False], tts_model: str) -> str: ...
def prompt_from_file(path: str, *, required: bool, tts_model: str) -> str | None:
    """Build the system prompt from a character file, with the voice rules.

    Parameters
    ----------
    path : str
        The file, as ``system_prompt_from_file`` reads it.
    required : bool
        What a file that cannot be used means. True (``--prompt-file``) returns None, so
        the caller can stop. False (``FISH_VOICE_SYSTEM_PROMPT_FILE``) falls back to the
        default prompt. Either way a warning says why first.
    tts_model : str
        Fish TTS model id. It picks the voice rules (``default_system_prompt``): plain
        directions for ``drama-3``, listed cues for the S models.

    Returns
    -------
    str or None
        The file and the voice rules.
    """
    default = default_system_prompt(tts_model)
    composed = system_prompt_from_file(path, default)
    if composed is None and not required:
        return default
    return composed


def _system_prompt(tts_model: str) -> str:
    file = read_text(_PROMPT_FILE_ENV)
    # Read as written: a prompt set but blank means "no system prompt", so unlike the other
    # keys a blank value still counts here.
    inline = read_verbatim(_PROMPT_ENV)
    if file:
        if inline is not None:
            warn(f"fish-voice: {_PROMPT_FILE_ENV} is set, so {_PROMPT_ENV} is ignored")
        return prompt_from_file(file, required=False, tts_model=tts_model)
    return default_system_prompt(tts_model) if inline is None else inline
