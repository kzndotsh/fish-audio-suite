"""The full-screen app's conversation pane and chat list, driven headless.

The app never changes the chat: each key sends a ``ChatCommand`` to the session, and the
pane redraws from the ``ChatShown`` the session answers with.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest
from session_fakes import FakeBackend, hello_tokens, quick_config, speak_with_fakes
from textual.content import Content
from textual.geometry import Region
from textual.pilot import Pilot
from textual.widget import Widget
from textual.widgets import Input, OptionList, Static, TextArea
from voice_fakes import ScriptedMic, install_gate

from fish_audio_suite_kit import CueStyle
from fish_audio_suite_voice.cli.chat_screens import ChatPicker, when_label
from fish_audio_suite_voice.cli.diagnostics import DiagnosticsScreen
from fish_audio_suite_voice.cli.history_pane import Bubble, Conversation, TurnRow
from fish_audio_suite_voice.cli.tui import VoiceApp
from fish_audio_suite_voice.cli.turn_editor import TurnEditor
from fish_audio_suite_voice.session.chat_store import ChatFile, load_chat
from fish_audio_suite_voice.session.commands import (
    ChatCommand,
    DeleteChat,
    DeleteTurn,
    EditMessage,
    EditReply,
    NewChat,
    OpenChat,
    RenameChat,
    SetHidden,
    TryAgain,
    Undo,
)
from fish_audio_suite_voice.session.conversation import Conversation as Record
from fish_audio_suite_voice.session.conversation import HistoryView
from fish_audio_suite_voice.session.duplex import duplex_turns
from fish_audio_suite_voice.session.events import (
    BargedIn,
    Bye,
    ChatShown,
    EventBus,
    ExitCode,
    Heard,
    Listening,
    Notice,
    ReplyEnd,
    ReplyHeard,
    ReplyToken,
    SessionState,
    Speaking,
    TurnEnded,
)
from fish_audio_suite_voice.session.inputs import LiveInput
from fish_audio_suite_voice.session.latency import LatencySnapshot
from fish_audio_suite_voice.session.signals import DuplexSession
from fish_audio_suite_voice.tts.speaker import FishSpeaker


def _text(widget: Widget) -> str:
    """What a row of the pane shows: each of its visible lines, a bubble as ``side: words``.

    The side is whose the bubble is, ``you`` or ``ai``.
    """
    if isinstance(widget, Bubble):
        (side,) = [side for side in ("you", "ai") if widget.has_class(side)]
        return f"{side}: {widget.content}"
    if isinstance(widget, Static):
        return str(widget.content)
    lines = [_text(child) for child in widget.children if child.display]
    return "\n".join(line for line in lines if line)


class _SpyInput(LiveInput):
    """A ``LiveInput`` that remembers each change the app sent and each stop."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[ChatCommand] = []
        self.stops = 0

    def send(self, command: ChatCommand) -> None:
        self.sent.append(command)
        super().send(command)

    def stop_reply(self) -> None:
        self.stops += 1
        super().stop_reply()


class _Harness:
    def __init__(
        self,
        chat_dir: Path | None = None,
        shape: Callable[[str], str] | None = None,
        editor: str = "vi",
        *,
        show_cues: bool = False,
    ) -> None:
        self.bus = EventBus()
        self.session = DuplexSession()
        self.live = _SpyInput()
        self.toasts: list[str] = []
        self.copied: list[str] = []
        self.app = VoiceApp(
            self._until_quit,
            live=self.live,
            session=self.session,
            bus=self.bus,
            chat_dir=chat_dir,
            shape=shape,
            editor=editor,
            show_cues=show_cues,
        )
        self.app.notify = lambda message, **_kwargs: self.toasts.append(str(message))

        def copy(text: str) -> None:
            self.copied.append(text)

        self.app.copy_to_clipboard = copy

    async def _until_quit(self) -> int:
        await asyncio.to_thread(self.session.quit_requested.wait, 15)
        self.bus.emit(Bye(ExitCode.OK))
        return 0

    @property
    def pane(self) -> Conversation:
        return self.app.screen_stack[0].query_one(Conversation)

    def rows(self) -> list[TurnRow]:
        return [child for child in self.pane.children if isinstance(child, TurnRow)]

    def lines(self) -> list[str]:
        return [_text(child) for child in self.pane.children]


def _drive(harness: _Harness, scenario: Callable[[Pilot[int]], Awaitable[None]]) -> None:
    async def main() -> None:
        async with harness.app.run_test(size=(120, 40)) as pilot:
            try:
                await scenario(pilot)
            finally:
                harness.session.request_quit()

    asyncio.run(asyncio.wait_for(main(), 20))


async def _until(pilot: Pilot[int], ready: Callable[[], bool], timeout_s: float = 15.0) -> None:
    """Pause until ``ready()`` holds. A slow runner lays the screen out later than a fixed pause.

    The limit is a tripwire for a hang: a loaded Windows runner took over 5 s after an Escape.

    ``ready`` raising ``ValueError`` (a widget not mounted yet) counts as not ready.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        with contextlib.suppress(ValueError, LookupError):
            if ready():
                return
        assert time.monotonic() < deadline, "the screen never reached the state the test waits for"
        await pilot.pause(0.02)


async def _until_still(pilot: Pilot[int], widget: Widget, timeout_s: float = 15.0) -> None:
    """Pause until ``widget`` is laid out and stays put for one frame, so a click lands on it.

    A fixed pause after the layout changes is too short on a slow runner.
    """
    deadline = time.monotonic() + timeout_s
    before = widget.region
    while True:
        await pilot.pause(0.05)
        now = widget.region
        if now and now == before:
            return
        assert time.monotonic() < deadline, f"{widget!r} never stopped moving"
        before = now


def _laid_out(*widgets: Widget) -> bool:
    """Whether every widget has a place on the screen, so it can be measured or clicked."""
    return all(bool(widget.region) for widget in widgets)


# ``pilot.press`` sends each key once Textual's ``wait_for_idle`` says the process is idle. That
# is a guess from CPU time, and on Windows the CPU clock moves in 15.6 ms steps, so it often
# reads idle at once: the next key then lands before a handler the last key queued has run
# (the pane's focus handler, the editor's mount). The helpers below wait for that handler's
# effect before the test sends the next key.


async def _taken(pilot: Pilot[int], harness: _Harness) -> None:
    """Wait until the app has applied every event emitted so far.

    An emit sets the app's wake flag and the app clears it as it drains the queue, all of it.
    """
    await _until(pilot, lambda: not harness.app._wake_pending.is_set())


async def _show(pilot: Pilot[int], harness: _Harness, shown: ChatShown) -> None:
    """Send the session's record, and wait until the pane has drawn it."""
    harness.bus.emit(shown)
    await _taken(pilot, harness)


async def _enter_pane(pilot: Pilot[int], harness: _Harness) -> None:
    """Tab from the input line to the pane, and wait until the pane selects the newest turn."""
    await pilot.press("tab")
    await _until(
        pilot,
        lambda: (
            harness.app.focused is harness.pane
            and harness.pane.selected is not None
            and harness.pane.selected.id == harness.rows()[-1].turn.id
        ),
    )


async def _open_editor(pilot: Pilot[int], harness: _Harness, key: str = "e") -> None:
    """Press ``key`` on the selected turn, and wait until its editor has the keyboard."""
    await pilot.press(key)
    await _until(pilot, lambda: _editing(harness))


async def _close_editor(pilot: Pilot[int], harness: _Harness, key: str = "escape") -> None:
    """Press ``key`` in the editor, and wait until it has closed and the pane has the keyboard."""
    await pilot.press(key)
    await _until(pilot, lambda: not harness.pane.editing and harness.app.focused is harness.pane)


def _record() -> Record:
    """Three turns: the first with a cue, the second hidden, the third edited."""
    record = Record("be brief")
    for user, reply in (("one", "[calm] first."), ("two", "second."), ("three", "third.")):
        record.add_user_line(user)
        record.add_reply(reply, interrupted=False)
    record.set_hidden(record.turns[1].id, hidden=True)
    record.edit_reply(record.turns[2].id, "a better third.")
    return record


def _shown(record: Record, *, window: int = 1, file: Path | None = None) -> ChatShown:
    sent = frozenset(turn.id for turn in HistoryView(window).sent(record))
    return ChatShown(record.id, tuple(record.turns), sent, file)


def test_the_pane_shows_every_turn_as_it_was_heard_and_marks_hidden_and_edited_ones() -> None:
    harness = _Harness()

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(_record()))
        # The first turn is older than the model is sent, which only Diagnostics says.
        assert harness.lines() == [
            "you: one\nai: first.",
            "you: two\nai: second.\nhidden from AI",
            "you: three\nai: a better third.\nedited",
        ]
        assert [row.has_class("hidden") for row in harness.rows()] == [False, True, False]

    _drive(harness, scenario)


def test_show_cues_draws_each_reply_with_its_cues_and_tags() -> None:
    harness = _Harness(show_cues=True)
    record = Record("be brief")
    record.add_user_line("one")
    record.add_reply("[warm] Okay. <break> <whisper>There</whisper> it is.", interrupted=False)

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        assert harness.lines() == [
            "you: one\nai: [warm] Okay. <break> <whisper>There</whisper> it is."
        ]

    _drive(harness, scenario)


def test_show_cues_dims_the_words_not_heard_yet_and_the_cues_among_them() -> None:
    harness = _Harness(show_cues=True)

    async def scenario(pilot: Pilot[int]) -> None:
        pane = harness.pane
        pane.show_reply("[warm] Okay. <break> There [soft] it is.")
        pane.show_heard(len("Okay. <break> There"))
        await pilot.pause()
        content = pane._reply_content()
        assert content.plain == "[warm] Okay. <break> There [soft] it is."
        unheard = [content.plain[s.start : s.end] for s in content.spans if "dim" in str(s.style)]
        assert unheard == ["[soft]", "it is."]
        pane.end_playback()
        assert not [s for s in pane._reply_content().spans if "dim" in str(s.style)]

    _drive(harness, scenario)


def test_keys_on_the_focused_pane_send_changes_for_the_selected_turn() -> None:
    harness = _Harness()
    record = _record()
    one, two, three = (turn.id for turn in record.turns)

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        await _enter_pane(pilot, harness)
        assert harness.pane.selected is not None
        assert harness.pane.selected.id == three  # the newest turn is selected first
        await pilot.press("k", "h")  # up to the hidden turn, and show it again
        await pilot.press("up", "h")  # the first turn, and hide it
        await pilot.press("j", "d", "z")
        assert harness.live.sent == [
            SetHidden(two, hidden=False),
            SetHidden(one, hidden=True),
            DeleteTurn(two),
            Undo(),
        ]
        assert [row.has_class("selected") for row in harness.rows()] == [False, False, True]
        assert harness.toasts == [
            "Message shown to AI again · z to undo",
            "Message hidden from AI · z to undo",
            "Message deleted · z to undo",
        ]

    _drive(harness, scenario)


def test_the_selected_turn_shows_its_keys_and_y_copies_the_reply_without_cues() -> None:
    harness = _Harness()

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(_record()))
        await _enter_pane(pilot, harness)
        await pilot.press("g")  # the first turn
        first = harness.rows()[0]
        assert _text(first).splitlines()[-1] == (
            "e Edit reply   E Edit my message   y Copy   h Hide   d Delete"
        )
        assert "e Edit reply" not in _text(harness.rows()[1])  # only on the selected turn
        await pilot.press("y")
        assert harness.copied == ["first."]
        assert harness.toasts == ["Copied"]
        await pilot.press("j")
        assert _text(harness.rows()[1]).splitlines()[-1].endswith("h Show   d Delete")
        await pilot.press("escape")  # back to typing: no keys under any turn
        await _until(pilot, lambda: all("Delete" not in _text(row) for row in harness.rows()))

    _drive(harness, scenario)


def test_r_tries_the_newest_reply_again_and_is_offered_only_when_it_can() -> None:
    harness = _Harness()
    record = _record()
    three = record.turns[2].id

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        await _enter_pane(pilot, harness)
        assert "r Try again" in _text(harness.rows()[2])
        commands = harness.app.get_system_commands(harness.app.screen)
        assert next(iter(commands)).title == "Try again"
        await pilot.press("k", "r")  # an older turn: nothing to try again
        assert "r Try again" not in _text(harness.rows()[1])
        assert harness.live.sent == []
        await pilot.press("j", "r")
        assert harness.live.sent == [TryAgain(three)]
        assert harness.toasts == ["Trying again · z to undo"]
        # The session drops the reply and answers the same line: it is drawn once.
        record.try_again(three)
        harness.bus.emit(_shown(record))
        harness.bus.emit(Heard("three", 0.0))
        harness.bus.emit(ReplyToken("A third try."))
        await _until(
            pilot,
            lambda: (
                [line.splitlines()[0] for line in harness.lines()[-2:]]
                == ["you: three", "ai: A third try."]
            ),
        )
        await pilot.press("r")  # a reply is in progress
        assert harness.live.sent == [TryAgain(three)]
        assert "Try again" not in [
            c.title for c in harness.app.get_system_commands(harness.app.screen)
        ]

    _drive(harness, scenario)


def test_g_goes_to_the_first_turn_and_end_follows_the_newest_again() -> None:
    harness = _Harness()
    record = _record()

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        await _enter_pane(pilot, harness)
        await pilot.press("home")
        assert harness.pane.selected is not None
        assert harness.pane.selected.id == record.turns[0].id
        record.add_user_line("four")
        await _show(pilot, harness, _shown(record))
        assert harness.pane.selected.id == record.turns[0].id  # reading back: it stays put
        await pilot.press("G")
        assert harness.pane.selected.id == record.turns[-1].id
        record.add_user_line("five")
        await _show(pilot, harness, _shown(record))
        assert harness.pane.selected.id == record.turns[-1].id  # following: the new turn

    _drive(harness, scenario)


def test_coming_back_to_the_pane_selects_the_newest_turn_again() -> None:
    harness = _Harness()
    record = _record()
    newest = record.turns[-1].id

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        harness.pane.focus()
        await _until(pilot, lambda: harness.pane.selected is not None)
        await pilot.press("k", "k")
        assert harness.pane.selected is not None
        assert harness.pane.selected.id != newest
        harness.app.query_one("#line").focus()
        harness.pane.focus()
        await _until(
            pilot,
            lambda: harness.pane.selected is not None and harness.pane.selected.id == newest,
        )

    _drive(harness, scenario)


def test_the_edit_keys_type_into_the_input_line_while_it_has_focus() -> None:
    harness = _Harness()

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(_record()))
        await pilot.press("e", "d", "h", "z", "k", "y", "g")
        line = harness.app.query_one(Input)
        await _until(pilot, lambda: line.value == "edhzkyg")
        assert harness.live.sent == []

    _drive(harness, scenario)


def _editor(harness: _Harness) -> TextArea:
    return harness.pane.query_one(TurnEditor).query_one(TextArea)


def _editing(harness: _Harness) -> bool:
    """Whether the editor is open and has the keyboard, so the next key reaches it."""
    return harness.pane.editing and harness.app.focused is _editor(harness)


def test_a_reply_is_rewritten_in_place_without_its_cues_and_saved_or_left_as_it_was() -> None:
    harness = _Harness()
    record = Record("be brief")
    record.add_user_line("Name the cat")
    record.add_reply("[warm] How about Pepper? [playful] It suits him.", interrupted=False)
    turn = record.turns[0].id

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        await _enter_pane(pilot, harness)
        await _open_editor(pilot, harness)
        row = harness.rows()[0]
        assert _editor(harness).text == "How about Pepper? It suits him."
        # The reply line gives way to the editor, which lists its own keys.
        assert _text(row).splitlines() == [
            "you: Name the cat",
            "enter Save   esc Cancel   ^e Open in editor",
        ]
        harness.bus.emit(Speaking())  # even with a reply playing, the editor has Escape
        await _until(pilot, lambda: harness.app.view.state is SessionState.SPEAKING)
        assert "Mic off while you edit" in str(harness.app.query_one("#state", Static).content)
        await _close_editor(pilot, harness)  # closes the editor, and stops no reply
        assert (harness.live.sent, harness.live.stops) == ([], 0)
        assert harness.pane.selected is not None
        assert harness.pane.selected.id == turn

        await _open_editor(pilot, harness)
        _editor(harness).load_text("   ")
        await pilot.press("enter")  # blank: refused, and the editor stays
        await _until(pilot, lambda: len(harness.toasts) == 1)
        assert harness.pane.editing
        assert harness.toasts[-1] == "A reply cannot be blank. Hide or delete the turn instead."
        _editor(harness).load_text("How about Bart")
        _editor(harness).move_cursor(_editor(harness).document.end)
        await pilot.press("question_mark")
        await _close_editor(pilot, harness, "enter")
        # The cue the reply opened with still leads it; the others went with the edit.
        assert harness.live.sent == [EditReply(turn, "[warm] How about Bart?")]
        assert harness.toasts[-1] == "Reply edited · z to undo"

    _drive(harness, scenario)


def test_ctrl_j_starts_a_new_line_and_ctrl_e_hands_the_text_to_the_editor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _Harness(editor="my-editor --wait")
    record = _record()
    ran: list[list[str]] = []

    def edit_in_place(command: list[str], **_kwargs: object) -> None:
        ran.append(command[:-1])
        path = Path(command[-1])
        path.write_text(path.read_text(encoding="utf-8") + " Bart.\n", encoding="utf-8")

    monkeypatch.setattr("fish_audio_suite_voice.cli.turn_editor.subprocess.run", edit_in_place)
    monkeypatch.setattr(harness.app, "suspend", contextlib.nullcontext)

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        await _enter_pane(pilot, harness)
        await _open_editor(pilot, harness)
        await pilot.press("ctrl+j", "B")
        await _until(pilot, lambda: _editor(harness).text.endswith("B"))
        assert _editor(harness).text == "a better third.\nB"
        await pilot.press("ctrl+e")
        await _until(pilot, lambda: ran != [])
        assert ran == [["my-editor", "--wait"]]
        assert _editor(harness).text == "a better third.\nB Bart."
        await pilot.press("tab")  # the editor keeps the focus until it is closed
        assert harness.pane.editing
        assert isinstance(harness.app.focused, TextArea)

    _drive(harness, scenario)


def test_the_mic_is_off_while_a_line_is_edited_and_comes_back_as_it_was() -> None:
    harness = _Harness()

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(Listening())
        await _show(pilot, harness, _shown(_record()))
        state = harness.app.screen_stack[0].query_one("#state", Static)
        hint = harness.app.screen_stack[0].query_one("#hint", Static)
        await _enter_pane(pilot, harness)
        await _open_editor(pilot, harness)
        assert harness.live.muted
        assert str(state.content) == "○ Mic off while you edit"
        assert str(hint.content) == "it comes back when you're done"
        assert not harness.app.check_action("unmute", ())  # F2 waits for the editor
        await _close_editor(pilot, harness)
        assert not harness.live.muted
        assert str(state.content) == "● Listening"
        # A mic the user had turned off stays off after the editor closes.
        await pilot.press("f2")
        await _open_editor(pilot, harness, "E")
        await _close_editor(pilot, harness)
        assert harness.live.muted

    _drive(harness, scenario)


def test_shift_e_rewrites_the_selected_line_in_place_and_sends_it_again() -> None:
    harness = _Harness()
    record = _record()
    two = record.turns[1].id

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        await _enter_pane(pilot, harness)
        await pilot.press("k")
        assert "E Edit my message" in _text(harness.rows()[1])
        await _open_editor(pilot, harness, "E")
        assert _editor(harness).text == "two"
        assert not _text(harness.rows()[1]).startswith("you: two")
        await pilot.press("exclamation_mark")
        await _close_editor(pilot, harness, "enter")
        assert harness.live.sent == [EditMessage(two, "two!")]
        assert harness.toasts[-1] == "Message edited and sent again · z to undo"
        await pilot.press("E")  # the line is being answered: no more edits until it is
        assert not harness.pane.editing

    _drive(harness, scenario)


def test_an_editor_closes_when_its_turn_leaves_the_chat() -> None:
    harness = _Harness()
    record = _record()

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        await _enter_pane(pilot, harness)
        await _open_editor(pilot, harness)
        assert harness.live.muted
        record.delete_turn(record.turns[2].id)
        await _show(pilot, harness, _shown(record))
        assert not harness.pane.editing
        assert not harness.live.muted

    _drive(harness, scenario)


def test_the_session_s_answer_redraws_the_pane_while_a_line_is_edited() -> None:
    harness = _Harness()
    record = _record()

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        await _enter_pane(pilot, harness)
        await _open_editor(pilot, harness)
        harness.bus.emit(Listening())
        harness.bus.emit(Notice("[a note]"))
        record.delete_turn(record.turns[0].id)
        await _show(pilot, harness, _shown(record))
        assert harness.pane.editing  # its turn is still there
        await _close_editor(pilot, harness)
        assert "[a note]" in harness.lines()
        assert [row.turn.user for row in harness.rows()] == ["two", "three"]
        state = harness.app.screen_stack[0].query_one("#state", Static)
        assert str(state.content) == "● Listening"
        await pilot.press("f12")
        assert isinstance(harness.app.screen, DiagnosticsScreen)
        session = str(harness.app.screen.query_one("#session", Static).content)
        assert "the model sees 1 of 2 turns" in session

    _drive(harness, scenario)


def _bubbles(row: TurnRow) -> tuple[Widget, Widget]:
    """The boxes of a recorded turn's bubbles: the user's, then the reply's."""
    you, reply = row.query(Bubble)
    return you.query_one(".text"), reply.query_one(".text")


def test_clicking_a_message_selects_its_turn_and_a_second_click_edits_it() -> None:
    harness = _Harness()
    record = _record()

    def selected(turn: int) -> bool:
        return (
            harness.pane.selected is not None and harness.pane.selected.id == record.turns[turn].id
        )

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(_shown(record))
        await _until(
            pilot, lambda: _laid_out(*_bubbles(harness.rows()[0]), *_bubbles(harness.rows()[1]))
        )
        first = harness.rows()[0]
        you, reply = _bubbles(first)
        assert await pilot.click(reply)  # from the composer: select, do not edit yet
        await _until(pilot, lambda: selected(0) and "e Edit reply" in _text(first))
        assert harness.app.focused is harness.pane
        assert not harness.pane.editing
        other = _bubbles(harness.rows()[1])[0]
        await _until(pilot, lambda: _laid_out(other))
        assert await pilot.click(other)  # another turn's message
        await _until(pilot, lambda: selected(1))
        assert not harness.pane.editing
        its_reply = _bubbles(harness.rows()[1])[1]
        await _until(pilot, lambda: _laid_out(its_reply))
        assert await pilot.click(its_reply)  # its reply, now selected
        await _until(pilot, lambda: _editing(harness))
        assert _editor(harness).text == "second."
        await pilot.press("escape")
        await _until(pilot, lambda: not harness.pane.editing and _laid_out(you))
        assert await pilot.click(you)  # the first turn again, then its own line
        await _until(pilot, lambda: selected(0) and _laid_out(you))
        assert await pilot.click(you)
        await _until(pilot, lambda: _editing(harness))
        assert _editor(harness).text == "one"

    _drive(harness, scenario)


def _click_action(pilot: Pilot[int], row: TurnRow, label: str) -> Awaitable[bool]:
    """Click the item of the row's action hint that reads ``label``."""
    hint = row.query_one(".actions", Static)
    at = str(hint.content).index(label)
    return pilot.click(hint, offset=(hint.content_region.x - hint.region.x + at, 0))


def test_each_item_of_the_action_hint_runs_its_action_when_clicked() -> None:
    harness = _Harness()
    record = _record()
    one = record.turns[0].id

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(record))
        await _enter_pane(pilot, harness)
        await pilot.press("g")
        first = harness.rows()[0]
        hint = first.query_one(".actions", Static)
        await _until(pilot, lambda: "Copy" in str(hint.content))
        await _until_still(pilot, hint)
        assert await _click_action(pilot, first, "Copy")
        assert await _click_action(pilot, first, "Hide")
        await _until(pilot, lambda: len(harness.live.sent) == 1)
        assert harness.copied == ["first."]
        assert harness.live.sent == [SetHidden(one, hidden=True)]
        assert harness.pane.selected is not None
        assert harness.pane.selected.id == one
        assert await _click_action(pilot, first, "Edit my message")
        await _until(pilot, lambda: _editing(harness))
        assert _editor(harness).text == "one"
        # A blank between items does nothing.
        await _close_editor(pilot, harness)
        await _until_still(pilot, hint)
        gap = str(hint.content).index("   ")
        assert await pilot.click(hint, offset=(hint.content_region.x - hint.region.x + gap, 0))
        assert not harness.pane.editing
        assert len(harness.live.sent) == 1

    _drive(harness, scenario)


def test_the_turn_in_progress_takes_no_clicks() -> None:
    harness = _Harness()
    record = _record()

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(_shown(record, window=10))
        harness.bus.emit(Heard("four", 0.0))
        harness.bus.emit(ReplyToken("fourth."))
        await _until(
            pilot,
            lambda: (
                len(_live(harness)) == 2
                and _laid_out(*(b.query_one(".text") for b in _live(harness)))
            ),
        )
        you, reply = _live(harness)
        assert await pilot.click(you.query_one(".text"))
        assert await pilot.click(reply.query_one(".text"))
        await pilot.pause(0.05)
        assert harness.app.focused is not harness.pane
        assert not harness.pane.editing

    _drive(harness, scenario)


def _record_of(turns: int) -> Record:
    record = Record("be brief")
    for n in range(turns):
        record.add_user_line(f"question {n}")
        record.add_reply(f"answer {n}.", interrupted=False)
    return record


def _in_view(harness: _Harness, widget: Widget) -> bool:
    region = widget.region
    return bool(region) and harness.pane.scrollable_content_region.contains_region(region)


def test_the_selected_turn_and_its_action_hint_are_scrolled_fully_into_view() -> None:
    harness = _Harness()
    record = _record_of(12)  # more than fit in the pane

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(_shown(record))
        await _until(pilot, lambda: len(harness.rows()) == 12)
        first, newest = harness.rows()[0], harness.rows()[-1]
        await pilot.press("tab")  # selects the newest turn, which grows its hint
        await _until(pilot, lambda: _in_view(harness, newest.query_one(".actions")))
        await pilot.press("g")
        await _until(pilot, lambda: _in_view(harness, first.query_one(".actions")))
        await pilot.press("G")
        await _until(pilot, lambda: _in_view(harness, _bubbles(newest)[0]))
        assert await pilot.click(_bubbles(newest)[0])  # its line, now selected
        await _until(pilot, lambda: _editing(harness))
        editor = harness.pane.query_one(TurnEditor)
        await _until(pilot, lambda: _in_view(harness, editor))
        await pilot.press("escape")
        await _until(pilot, lambda: not harness.pane.editing)
        harness.app.query_one("#line").focus()
        await _until(pilot, lambda: not newest.query_one(".actions").region)
        reply = _bubbles(newest)[1]
        # The hint just closed, so the pane is moving: click once the reply is in view and
        # has stopped, or the click lands beside it.
        await _until(pilot, lambda: _in_view(harness, reply))
        await _until_still(pilot, reply)
        assert await pilot.click(reply)  # clicked from the composer
        await _until(pilot, lambda: _in_view(harness, newest.query_one(".actions")))

    _drive(harness, scenario)


def _opacity(row: TurnRow) -> float:
    """How opaque the row's user bubble is drawn, every dimming of it and its row included."""
    return _bubbles(row)[0].opacity


def _visible(harness: _Harness) -> list[TurnRow]:
    """The rows whose user bubble is wholly in view, top to bottom."""
    return [row for row in harness.rows() if _in_view(harness, _bubbles(row)[0])]


def _faded_to_the_top(harness: _Harness) -> bool:
    """Whether the rows in view grow fainter toward the top, and the lowest is full."""
    levels = [_opacity(row) for row in _visible(harness)]
    if len(levels) < 3:
        return False
    return levels == sorted(levels) and levels[0] < 0.9 and levels[-1] == 1.0


def test_messages_fade_toward_the_top_of_the_pane_but_never_the_selected_turn() -> None:
    harness = _Harness()
    record = _record_of(12)  # more than fit in the pane
    record.set_hidden(record.turns[1].id, hidden=True)

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(_shown(record))
        await _until(pilot, lambda: _faded_to_the_top(harness))
        await _enter_pane(pilot, harness)
        await pilot.press("g")  # the first turn, at the top and selected: full
        first, second = harness.rows()[:2]
        await _until(pilot, lambda: _visible(harness)[:1] == [first] and _opacity(first) == 1.0)
        assert _opacity(second) < 1.0
        # Back to typing: the first turn fades with the rest. The hidden one below it is
        # faded less for where it sits, but keeps its own dimming on top.
        await pilot.press("escape")
        await _until(pilot, lambda: _opacity(first) < 1.0)
        assert _opacity(second) < _opacity(first)
        assert _opacity(second) <= 0.5
        # Scrolled to the end, the rows at the bottom are full again.
        harness.pane.scroll_end(animate=False)
        await _until(pilot, lambda: _faded_to_the_top(harness))

    _drive(harness, scenario)


def test_a_recorded_turn_takes_the_place_of_the_turn_in_progress() -> None:
    harness = _Harness()
    record = _record()

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(_shown(record, window=10))
        harness.bus.emit(Heard("four", 0.0))
        harness.bus.emit(ReplyToken("[calm] fourth."))
        harness.bus.emit(ReplyEnd("[calm] fourth."))
        harness.bus.emit(Notice("[after the reply]"))
        await _taken(pilot, harness)
        assert harness.lines()[-3:] == ["you: four", "ai: fourth.", "[after the reply]"]
        record.add_user_line("four")
        record.add_reply("[calm] fourth.", interrupted=True)
        await _show(pilot, harness, _shown(record, window=10))
        # Cut off: the reply ends in a dim ellipsis, and the turn says so in words.
        assert harness.lines()[-2:] == ["you: four\nai: fourth.…\ncut off", "[after the reply]"]

    _drive(harness, scenario)


def test_a_whispered_reply_shows_no_tags_and_keeps_its_shape_once_recorded() -> None:
    harness = _Harness()
    record = Record("s")
    reply = "[soft] Over here.\n\n<whisper>Quietly now.</whisper>\n\nThat was close."

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(Heard("where are you", 0.0))
        seen: list[str] = []
        for piece in (
            "[soft] Over here.\n\n<whis",
            "per>Quietly now.</whisper>\n\n",
            "That was close.",
        ):
            harness.bus.emit(ReplyToken(piece))
            await _taken(pilot, harness)
            seen.append(harness.lines()[-1])
        harness.bus.emit(ReplyEnd(reply))
        await _taken(pilot, harness)
        live = harness.lines()[-1]
        # Half a tag never shows, nor a whole one, and the paragraphs share one line.
        assert seen[0] == "ai: Over here."
        assert not any("<" in line or "whis" in line for line in [*seen, live])
        assert live == "ai: Over here. Quietly now. That was close."
        record.add_user_line("where are you")
        record.add_reply(
            "[soft] Over here. <whisper>Quietly now.</whisper> That was close.", interrupted=False
        )
        await _show(pilot, harness, _shown(record, window=10))
        assert (
            harness.lines()[-1] == "you: where are you\nai: Over here. Quietly now. That was close."
        )

    _drive(harness, scenario)


def _live(harness: _Harness) -> list[Bubble]:
    """The bubbles of the turn in progress, which no recorded turn holds yet."""
    return [child for child in harness.pane.children if isinstance(child, Bubble)]


def _box(bubble: Bubble) -> Region:
    """Where the bubble's bordered box is drawn on the screen."""
    return bubble.query_one(".text").region


def test_a_line_in_progress_sits_where_its_recorded_bubble_will() -> None:
    harness = _Harness()
    record = _record()

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(_shown(record, window=10))
        harness.bus.emit(Heard("four", 0.0))
        await _until(
            pilot,
            lambda: (
                len(_live(harness)) == 1
                and bool(_box(_live(harness)[0]))
                and _laid_out(harness.rows()[0].query_one(Bubble).query_one(".text"))
            ),
        )
        (live,) = _live(harness)
        assert _text(live) == "you: four"
        box = _box(live)
        # On the right, as the user's bubbles of the recorded turns are.
        assert box.right == _box(harness.rows()[0].query_one(Bubble)).right
        record.add_user_line("four")
        harness.bus.emit(_shown(record, window=10))
        await _until(
            pilot,
            lambda: (
                _live(harness) == []
                and _text(harness.rows()[-1].query_one(Bubble)) == "you: four"
                and bool(_box(harness.rows()[-1].query_one(Bubble)))
            ),
        )
        assert _live(harness) == []
        recorded = harness.rows()[-1].query_one(Bubble)
        assert _text(recorded) == "you: four"
        # Otherwise the bubble jumps sideways, or changes width, once its turn is recorded.
        assert (_box(recorded).x, _box(recorded).width) == (box.x, box.width)

    _drive(harness, scenario)


def test_a_turn_in_progress_is_laid_out_as_its_recorded_turn_will_be() -> None:
    harness = _Harness(shape=CueStyle.for_model("s2.1-pro", official=True, lead=False).shape)
    record = Record("be brief")

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(_shown(record))
        harness.bus.emit(Heard("hello", 0.0))
        harness.bus.emit(ReplyToken("[happy] Hi"))
        harness.bus.emit(ReplyToken(" there."))
        harness.bus.emit(Notice("[after the reply]"))
        await _until(
            pilot,
            lambda: (
                len(_live(harness)) == 2
                and _text(_live(harness)[1]) == "ai: Hi there."
                and all(bool(_box(bubble)) for bubble in _live(harness))
                and _laid_out(harness.pane.children[-1])
            ),
        )
        note = harness.pane.children[-1]
        assert _text(note) == "[after the reply]"
        note_y = note.region.y
        you, reply = _live(harness)
        assert [_text(you), _text(reply)] == ["you: hello", "ai: Hi there."]
        # No blank line between the user's bubble and the reply, as in a recorded turn.
        assert reply.region.y == you.region.y + you.region.height
        live = [_box(you), _box(reply)]
        assert live[1].x < live[0].x  # the reply on the left, the user's words on the right
        record.add_user_line("hello")
        record.add_reply("[happy] Hi there.", interrupted=False)
        harness.bus.emit(_shown(record))
        await _until(
            pilot,
            lambda: (
                _live(harness) == []
                and len(harness.rows()) == 1
                and all(bool(_box(bubble)) for bubble in harness.rows()[0].query(Bubble))
            ),
        )
        assert _live(harness) == []
        (row,) = harness.rows()
        recorded = list(row.query(Bubble))
        assert [_text(bubble) for bubble in recorded] == ["you: hello", "ai: Hi there."]
        # The recorded turn takes the place of the live one without moving a cell.
        assert [_box(bubble) for bubble in recorded] == live
        assert note.region.y == note_y  # and what came after it stays put

    _drive(harness, scenario)


def _dim(widget: Bubble) -> str:
    content = widget.content
    assert isinstance(content, Content)
    return "".join(
        content.plain[span.start : span.end] for span in content.spans if span.style == "dim"
    )


def test_the_words_of_a_reply_not_heard_yet_are_dim_until_they_play() -> None:
    harness = _Harness()
    reply = "Bart it is. Does he look like a Bart?"

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(Heard("Ha, I like that.", 0.0))
        harness.bus.emit(ReplyHeard(0))  # the sound card is about to play it
        harness.bus.emit(ReplyToken(f"[warm] {reply}"))
        await _taken(pilot, harness)
        live = _live(harness)[-1]
        assert str(live.content) == reply
        assert _dim(live) == reply
        harness.bus.emit(ReplyHeard(14))  # partway into "Does": only whole words count
        await _taken(pilot, harness)
        assert _dim(live) == " Does he look like a Bart?"
        harness.bus.emit(TurnEnded(LatencySnapshot()))  # played to the end
        await _taken(pilot, harness)
        assert _dim(live) == ""
        assert str(live.content) == reply

    _drive(harness, scenario)


def test_a_reply_talked_over_is_shown_whole_as_the_model_writes_on() -> None:
    harness = _Harness()

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(Heard("Name the cat", 0.0))
        harness.bus.emit(ReplyHeard(0))
        harness.bus.emit(ReplyToken("Bart it is. "))
        harness.bus.emit(ReplyHeard(6))
        harness.bus.emit(BargedIn())
        harness.bus.emit(ReplyToken("Does he look like a Bart?"))  # written after the cut
        harness.bus.emit(ReplyHeard(2))  # the rest, spoken again after a false alarm
        await _taken(pilot, harness)
        live = _live(harness)[-1]
        assert str(live.content) == "Bart it is. Does he look like a Bart?"
        assert _dim(live) == ""  # nothing dim: all of it is there to read

    _drive(harness, scenario)


def test_another_chat_replaces_everything_in_the_pane() -> None:
    harness = _Harness()

    async def scenario(pilot: Pilot[int]) -> None:
        harness.bus.emit(_shown(_record()))
        harness.bus.emit(Notice("[a note about the old chat]"))
        other = Record("be brief")
        other.add_user_line("hello again")
        await _show(pilot, harness, _shown(other))
        assert harness.lines() == ["you: hello again"]

    _drive(harness, scenario)


def _save(folder: Path, user: str, updated: str, reply: str = "ok.") -> Path:
    record = Record("be brief")
    record.add_user_line(user)
    record.add_reply(reply, interrupted=False)
    file = ChatFile.new(folder, record)
    file.save(record)
    data = json.loads(file.path.read_text(encoding="utf-8"))
    data["updated"] = updated
    file.path.write_text(json.dumps(data), encoding="utf-8")
    return file.path


def _prompts(harness: _Harness) -> list[str]:
    options = harness.app.screen.query_one(OptionList)
    return [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]


async def _open_chats(pilot: Pilot[int], harness: _Harness, options: int) -> None:
    """Open the chats dialog, and wait until it lists ``options`` lines and has the keyboard.

    The dialog reads the chat folder off the screen's thread after it opens.
    """
    await pilot.press("ctrl+o")
    await _until(
        pilot,
        lambda: (
            isinstance(harness.app.screen, ChatPicker)
            and isinstance(harness.app.focused, OptionList)
            and harness.app.focused.option_count == options
        ),
    )


async def _chats_closed(pilot: Pilot[int], harness: _Harness) -> None:
    """Wait until the chats dialog has closed. Enter on a line closes it from a message."""
    await _until(pilot, lambda: not isinstance(harness.app.screen, ChatPicker))


def test_the_chats_dialog_lists_each_chat_with_when_it_was_used_and_its_last_reply(
    tmp_path: Path,
) -> None:
    _save(tmp_path, "an older chat", "2026-01-01T10:00:00+00:00", "Try it with lemon.")
    newer = _save(tmp_path, "a newer chat", "2026-02-01T10:00:00+00:00", "[warm] Bart it is.")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    harness = _Harness(chat_dir=tmp_path)
    when = when_label(load_chat(newer).updated, datetime.now().astimezone())

    async def scenario(pilot: Pilot[int]) -> None:
        await _open_chats(pilot, harness, 3)
        prompts = _prompts(harness)
        assert prompts[0] == "+ New chat"
        title, last = prompts[1].split("\n")
        assert title.startswith("a newer chat ")
        assert title.endswith(f" {when}")
        assert last == "Bart it is."  # as it is heard, without its cue
        assert prompts[2].endswith("\nTry it with lemon.")
        assert len(prompts) == 3  # the broken file is left out
        assert harness.app.screen.query_one("#chat-search", Input).placeholder == "Search"
        await pilot.press("escape")

    _drive(harness, scenario)


def test_the_chats_dialog_opens_a_saved_chat_or_starts_a_new_one(tmp_path: Path) -> None:
    older = _save(tmp_path, "an older chat", "2026-01-01T10:00:00+00:00")
    newer = _save(tmp_path, "a newer chat", "2026-02-01T10:00:00+00:00")
    harness = _Harness(chat_dir=tmp_path)

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(Record("be brief"), file=older))
        await _open_chats(pilot, harness, 3)  # from the input line: it works while typing
        await pilot.press("down", "enter")
        await _chats_closed(pilot, harness)
        await _open_chats(pilot, harness, 3)
        await pilot.press("down", "down", "enter")  # the open chat: nothing to change
        await _chats_closed(pilot, harness)
        await _open_chats(pilot, harness, 3)
        await pilot.press("enter")  # + New chat
        await _chats_closed(pilot, harness)
        await _open_chats(pilot, harness, 3)
        await pilot.press("n")
        await _chats_closed(pilot, harness)
        await _open_chats(pilot, harness, 3)
        await pilot.press("escape")
        await _chats_closed(pilot, harness)
        assert harness.live.sent == [OpenChat(newer), NewChat(), NewChat()]
        assert harness.live.stops == 0

    _drive(harness, scenario)


def test_the_search_filters_the_chats_as_it_is_typed(tmp_path: Path) -> None:
    older = _save(tmp_path, "Recipe ideas", "2026-01-01T10:00:00+00:00", "Try it with lemon.")
    _save(tmp_path, "Trip planning", "2026-02-01T10:00:00+00:00", "The train is easier.")
    harness = _Harness(chat_dir=tmp_path)

    async def scenario(pilot: Pilot[int]) -> None:
        await _open_chats(pilot, harness, 3)
        search = harness.app.screen.query_one("#chat-search", Input)
        # The slash moves the keyboard to the search; on Windows the letters can land on the
        # list before that focus change has run, so wait for it before typing.
        await pilot.press("slash")
        await _until(pilot, lambda: harness.app.focused is search)
        await pilot.press(*"lemon")  # the last reply matches too
        await _until(pilot, lambda: search.value == "lemon" and len(_prompts(harness)) == 2)
        assert _prompts(harness)[1].startswith("Recipe ideas")
        await pilot.press("enter")  # to the first match
        await _until(pilot, lambda: isinstance(harness.app.focused, OptionList))
        await pilot.press("enter")  # then open it
        await _chats_closed(pilot, harness)
        assert harness.live.sent == [OpenChat(older)]

    _drive(harness, scenario)


def test_a_chat_is_renamed_in_the_dialog(tmp_path: Path) -> None:
    path = _save(tmp_path, "What should the cat be called?", "2026-01-01T10:00:00+00:00")
    harness = _Harness(chat_dir=tmp_path)

    async def scenario(pilot: Pilot[int]) -> None:
        await _open_chats(pilot, harness, 2)
        await pilot.press("r")  # on + New chat: nothing to rename
        assert not harness.app.screen.query_one("#chat-rename").display
        await pilot.press("down", "r")
        field = harness.app.screen.query_one("#chat-rename", Input)
        assert field.display
        assert field.value == "What should the cat be called?"
        field.value = "Cat names"
        await pilot.press("enter")
        await _until(pilot, lambda: isinstance(harness.app.focused, OptionList))
        assert harness.live.sent == [RenameChat(path, "Cat names")]
        assert _prompts(harness)[1].startswith("Cat names ")
        assert harness.toasts[-1] == "Chat renamed"
        await pilot.press("r", "escape")  # Escape drops a new name, then closes
        assert isinstance(harness.app.screen, ChatPicker)
        assert harness.live.sent == [RenameChat(path, "Cat names")]

    _drive(harness, scenario)


def test_a_chat_is_deleted_only_once_the_dialog_s_question_is_answered_yes(
    tmp_path: Path,
) -> None:
    path = _save(tmp_path, "Morning check-in", "2026-01-01T10:00:00+00:00")
    harness = _Harness(chat_dir=tmp_path)

    async def scenario(pilot: Pilot[int]) -> None:
        await _show(pilot, harness, _shown(Record("be brief"), file=path))
        await _open_chats(pilot, harness, 2)
        await pilot.press("down", "d")
        ask = harness.app.screen.query_one("#chat-ask", Static)
        assert str(ask.content) == "Delete 'Morning check-in'? y / n"
        await pilot.press("n")  # no: and n does not start a new chat here
        assert not ask.display
        assert harness.live.sent == []
        await pilot.press("d", "escape")
        assert isinstance(harness.app.screen, ChatPicker)
        await pilot.press("d", "y")
        assert harness.live.sent == [DeleteChat(path)]
        assert _prompts(harness) == ["+ New chat"]
        assert harness.toasts[-1] == "Chat deleted"

    _drive(harness, scenario)


def test_the_chat_list_drops_control_characters_from_a_title(tmp_path: Path) -> None:
    # A title comes from a file, which could hold a terminal escape that clears the screen.
    _save(tmp_path, "evil\x1b[2Jtitle", "2026-01-01T10:00:00+00:00")
    harness = _Harness(chat_dir=tmp_path)

    async def scenario(pilot: Pilot[int]) -> None:
        await _open_chats(pilot, harness, 2)
        assert _prompts(harness)[1].startswith("evil[2Jtitle ")
        await pilot.press("escape")

    _drive(harness, scenario)


def test_with_no_chat_folder_the_list_offers_only_a_new_chat() -> None:
    harness = _Harness()

    async def scenario(pilot: Pilot[int]) -> None:
        await _open_chats(pilot, harness, 1)
        await pilot.press("enter")
        await _chats_closed(pilot, harness)
        assert harness.live.sent == [NewChat()]

    _drive(harness, scenario)


def test_a_resumed_chat_is_edited_in_the_app_and_the_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _save(tmp_path, "an earlier line", "2026-01-01T10:00:00+00:00")
    config = replace(quick_config(), chat_dir=tmp_path, prompt="be brief")
    monkeypatch.setattr(
        "fish_audio_suite_voice.session.duplex.SessionMic", lambda *_a, **_k: ScriptedMic()
    )
    install_gate(monkeypatch)
    tts = FishSpeaker(api_key="k", voice_id="voice")
    speak_with_fakes(monkeypatch, tts)
    session = DuplexSession()
    live = LiveInput()
    live.mute()  # typed lines only: the scripted mic is never read

    async def runner() -> int:
        return await duplex_turns(
            config,
            tts,
            None,
            FakeBackend(hello_tokens),
            session,
            source=live,
            resumed=load_chat(path),
        )

    app = VoiceApp(runner, live=live, session=session, chat_dir=tmp_path)

    def rows() -> list[TurnRow]:
        pane = app.screen_stack[0].query_one(Conversation)
        return [child for child in pane.children if isinstance(child, TurnRow)]

    async def main() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await _until(pilot, lambda: len(rows()) == 1)
            await pilot.press(*"hi there", "enter")
            await _until(pilot, lambda: len(rows()) == 2)
            await pilot.press("tab")
            pane = app.screen_stack[0].query_one(Conversation)
            await _until(pilot, lambda: pane.selected is not None)
            await pilot.press("e")
            await _until(pilot, lambda: isinstance(app.focused, TextArea))
            editor = app.screen.query_one(TurnEditor).query_one(TextArea)
            assert editor.text == "Hello there friend."
            editor.load_text("Hi. How was your day?")
            await pilot.press("enter")
            await _until(pilot, lambda: "edited" in _text(rows()[-1]))
            await pilot.press("ctrl+q")

    asyncio.run(asyncio.wait_for(main(), 20))
    turns = load_chat(path).conversation.turns
    assert [turn.user for turn in turns] == ["an earlier line", "hi there"]
    reply = turns[1].reply
    assert reply is not None
    assert (reply.text, reply.edit) == ("Hello there friend.", "Hi. How was your day?")
    assert app.return_value == ExitCode.OK
