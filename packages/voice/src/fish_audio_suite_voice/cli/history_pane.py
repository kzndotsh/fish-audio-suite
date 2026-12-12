"""The conversation pane of the full-screen app: the chat's turns, and the turn in progress.

Between turns it draws the record the session sends (``ChatShown``): one row per turn, the
user's line and the reply as it is heard, without its cues (with them, styled, when
``FISH_VOICE_SHOW_CUES`` is on). While a turn happens it adds the
user's words and the reply as they arrive, and the next record takes their place. With the
pane focused, a turn can be selected and changed. Each change goes to the session as a
``ChatCommand``; the pane redraws only from the record the session sends back.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, ClassVar, Final, Literal

from textual.binding import Binding, BindingType
from textual.containers import HorizontalGroup, VerticalGroup, VerticalScroll
from textual.content import Content
from textual.events import Click
from textual.style import Style
from textual.timer import Timer
from textual.widgets import Input, Static

from fish_audio_suite_kit import split_cues, unclosed_cue_start
from fish_audio_suite_voice.cli.chat_screens import printable, spoken
from fish_audio_suite_voice.cli.turn_editor import EditKind, TurnEditor
from fish_audio_suite_voice.session.commands import (
    ChatCommand,
    DeleteTurn,
    EditMessage,
    EditReply,
    SetHidden,
    TryAgain,
    Undo,
)
from fish_audio_suite_voice.session.conversation import Turn
from fish_audio_suite_voice.session.events import ChatShown

__all__ = [
    "Bubble",
    "Conversation",
    "TurnRow",
    "fade_at",
    "heard_words",
    "marked",
]

# How long the words so far stay up after the last update with no turn made of them, as
# when the recogniser drops the turn as noise.
_HEARING_HOLD_S = 3.0
_CUT = ("…", "dim")  # ends a reply that was cut off
_UNHEARD = "dim"  # the words of a reply not played yet
_MARKUP = "italic $text-accent"  # a cue or tag, shown with FISH_VOICE_SHOW_CUES
# Any <tag> a model writes, such as <break>, which is not a paired tag Fish reads. Fish never
# gets it (the TTS scrubber drops it), but seeing it shows what the model tried.
_ANGLE_TAG_RE: Final = re.compile(r"</?[A-Za-z][\w-]{0,30}\s*/?>")
_WORD_RE: Final = re.compile(r"\S+")
_KEY = "bold $text-accent"
_UNDO_HINT = " · z to undo"
# Messages fade toward the top of the pane, so the newest read clearest: full in the lower
# part of the pane, easing down to the floor at the top edge.
_FADE_BAND = 0.4  # the top share of the pane that fades
_FADE_FLOOR = 0.4  # the opacity at the very top
_FADE_STEP = 0.05  # opacities are rounded to this, so a scroll restyles only rows that change


def fade_at(position: float) -> float:
    """Return how opaque a message is at ``position`` in the pane.

    Parameters
    ----------
    position : float
        Where the message's visible middle sits: 0 at the top edge, 1 at the bottom.

    Returns
    -------
    float
        Opacity from 0.4 at the top up to 1 in the lower 60 % of the pane, eased in between.

    Examples
    --------
    >>> fade_at(0.0), fade_at(0.2), fade_at(0.6)
    (0.4, 0.7, 1.0)
    """
    t = min(1.0, max(0.0, position / _FADE_BAND))
    eased = t * t * (3 - 2 * t)
    level = _FADE_FLOOR + (1 - _FADE_FLOOR) * eased
    return round(round(level / _FADE_STEP) * _FADE_STEP, 2)


def _with_lead_cue(before: str, text: str) -> str:
    """Return an edited reply led by the cue the reply opened with, unless it has its own.

    The editor shows a reply without its cues, so an edit saves none of them. The cue a
    reply opens with sets its mood, and keeping it is the one cue that maps without doubt
    onto the new text.
    """
    if text.startswith("["):
        return text
    for piece, is_cue in split_cues(before):
        if piece.strip():
            return f"{piece} {text}" if is_cue else text
    return text


def _heard_end(words: str, chars: int) -> int:
    """Return where the heard part of ``words`` ends: at ``chars``, back to a whole word."""
    if chars >= len(words):
        return len(words)
    end = max(0, chars)
    while end > 0 and not words[end].isspace():
        end -= 1
    return end


def _markup_pieces(text: str) -> list[tuple[str, bool]]:
    """Split a reply into its words and its markup: cues, paired tags and any other <tag>."""
    pieces: list[tuple[str, bool]] = []
    for piece, is_cue in split_cues(printable(text)):
        if is_cue:
            pieces.append((piece, True))
            continue
        at = 0
        for tag in _ANGLE_TAG_RE.finditer(piece):
            if tag.start() > at:
                pieces.append((piece[at : tag.start()], False))
            pieces.append((tag.group(), True))
            at = tag.end()
        if at < len(piece):
            pieces.append((piece[at:], False))
    return pieces


def _one_line(text: str) -> str:
    """Return ``text`` with each line's spaces collapsed, blank lines kept between paragraphs."""
    return "\n".join(" ".join(line.split()) for line in printable(text).split("\n")).strip()


def heard_words(words: str, chars: int) -> int:
    """Return how many words of a reply have been heard, its tags not counted.

    Parameters
    ----------
    words : str
        The reply as it is heard (``spoken``), on one line.
    chars : int
        Characters of it heard so far (``ReplyHeard``).

    Returns
    -------
    int
        The whole words before ``chars``, leaving out any ``<tag>`` ``spoken`` kept.

    Examples
    --------
    >>> heard_words("Okay. <break> There it is.", 20)
    2
    """
    head = words[: _heard_end(words, chars)]
    return sum(1 for word in head.split() if not _ANGLE_TAG_RE.fullmatch(word))


def marked(text: str, heard: int | None = None) -> Content:
    """Return a reply with its cues and tags shown, styled apart from its words.

    Used in place of the words alone when ``FISH_VOICE_SHOW_CUES`` is on.

    Parameters
    ----------
    text : str
        The reply as the model wrote it, cues and all.
    heard : int or None, optional
        Words of it heard so far (``heard_words``): the rest, and the cues among them, are
        dim. None shows it all as heard.

    Returns
    -------
    Content
        The reply, each cue and tag in the accent colour, nothing in it read as markup.

    Examples
    --------
    >>> marked("[warm] Hi <break> there.").plain
    '[warm] Hi <break> there.'
    >>> [span.style for span in marked("[warm] Hi there.", heard=1).spans]
    ['italic $text-accent', 'dim']
    """
    parts: list[tuple[str, str] | str] = []
    seen = 0
    for piece, is_markup in _markup_pieces(_one_line(text)):
        if is_markup:
            unheard = heard is not None and seen >= heard
            parts.append((piece, f"{_MARKUP} {_UNHEARD}" if unheard else _MARKUP))
            continue
        cut = len(piece)
        if heard is not None:
            for word in _WORD_RE.finditer(piece):
                if seen >= heard:
                    cut = word.start()
                    break
                seen += 1
        parts.append(piece[:cut])
        if cut < len(piece):
            parts.append((piece[cut:], _UNHEARD))
    return Content.assemble(*parts)


def _settled(text: str) -> str:
    # A reply still streaming can end in the first half of a cue ("[war", "<whis"). Leave
    # it out until it closes, so it never flashes up as words.
    return text[: unclosed_cue_start(text)]


# Marks the part of a turn's action hint that runs an action when clicked. It is not an
# ``@click`` link, which would paint every item in one link colour.
_ACTION_META = "turn_action"


def _hint(*items: tuple[str, str, str]) -> Content:
    """Return the action hint: each key and label, marked with the action a click on it runs."""
    parts: list[Content | str] = []
    for index, (key, label, action) in enumerate(items):
        if index:
            parts.append("   ")
        item = Content.assemble((key, _KEY), (f" {label}", "dim"))
        parts.append(item.stylize(Style.from_meta({_ACTION_META: action})))
    return Content.assemble(*parts)


class Bubble(HorizontalGroup):
    """One message in a bordered box: the user's on the right, the reply on the left.

    Parameters
    ----------
    content : Content
        The message as shown.
    side : {"you", "ai"}
        Who said it, which decides the side and the border colour.
    classes : str, optional
        More classes, such as ``pending`` for words not yet final.
    """

    def __init__(self, content: Content, *, side: Literal["you", "ai"], classes: str = "") -> None:
        self._content = content
        self._text = Static(content, classes="text")
        super().__init__(self._text, classes=f"bubble {side} {classes}".strip())

    @property
    def content(self) -> Content:
        """The message as shown."""
        return self._content

    def fade(self, opacity: float) -> None:
        """Fade the bordered box to ``opacity``, on top of any dimming of the bubble itself.

        Parameters
        ----------
        opacity : float
            0 to 1.
        """
        self._text.styles.opacity = opacity

    def update(self, content: Content) -> None:
        """Show ``content`` in place of the message.

        Parameters
        ----------
        content : Content
            The message as shown now.
        """
        self._content = content
        self._text.update(content)


class TurnRow(VerticalGroup):
    """One recorded turn: the user's line, the reply as heard, its notes and, when selected, its keys.

    Parameters
    ----------
    turn : Turn
        The turn to draw.
    """

    turn: Turn

    def __init__(self, turn: Turn, *, show_cues: bool = False) -> None:
        self._editing: EditKind | None = None
        self._show_cues = show_cues
        self._user = Bubble(Content(), side="you")
        self._reply = Bubble(Content(), side="ai")
        self._note = Static(classes="turn-note")
        self._keys = Static(classes="actions")
        super().__init__(self._user, self._reply, self._note, self._keys, classes="message turn")
        self.show(turn)

    def show(self, turn: Turn) -> None:
        """Draw the turn as it is now.

        Parameters
        ----------
        turn : Turn
            The turn.
        """
        self.turn = turn
        reply = turn.reply
        self._user.update(Content(printable(turn.user)))
        self._user.display = self._editing != "message"
        self._reply.display = reply is not None and self._editing != "reply"
        if reply is not None:
            cut = [_CUT] if reply.interrupted else []
            words = marked(reply.content) if self._show_cues else spoken(reply.content)
            self._reply.update(Content.assemble(words, *cut))
        notes = [
            note
            for note, on in (
                ("hidden from AI", turn.hidden),
                ("cut off", reply is not None and reply.interrupted and reply.edit is None),
                ("edited", reply is not None and reply.edit is not None),
            )
            if on
        ]
        self._note.display = bool(notes)
        self._note.update(Content.assemble((" · ".join(notes), "dim italic")))
        self.set_class(turn.hidden, "hidden")

    def open_editor(self, editor: TurnEditor) -> None:
        """Put ``editor`` in place of the line it edits.

        Parameters
        ----------
        editor : TurnEditor
            The editor, not yet mounted.
        """
        self._editing = editor.kind
        self.add_class("editing")
        self.mount(editor, after=self._reply if editor.kind == "reply" else self._user)
        self.show(self.turn)

    def close_editor(self) -> None:
        """Show the edited line again. The caller removes the editor."""
        self._editing = None
        self.remove_class("editing")
        self.show(self.turn)

    def fade(self, opacity: float) -> None:
        """Fade the turn's lines to ``opacity``, on top of the dimming of a hidden turn.

        Parameters
        ----------
        opacity : float
            0 to 1. An open editor is never faded.
        """
        self._user.fade(opacity)
        self._reply.fade(opacity)
        self._note.styles.opacity = opacity
        self._keys.styles.opacity = opacity

    def on_resize(self) -> None:
        """Keep the whole of the selected turn in view as it grows, while the pane is in use."""
        pane = self.parent
        if self.has_class("selected") and isinstance(pane, Conversation) and pane.has_focus_within:
            pane.show_selected()

    def show_keys(self, *, resend: bool, try_again: bool) -> None:
        """Show the keys that change this turn, under it while it is selected.

        Parameters
        ----------
        resend : bool
            Whether ``E`` applies: no turn is in progress.
        try_again : bool
            Whether ``r`` applies: the turn is the newest and no turn is in progress.
        """
        answered = self.turn.reply is not None
        keys = [("e", "Edit reply", "edit")] if answered else []
        keys += [("E", "Edit my message", "edit_message")] if resend else []
        keys += [("r", "Try again", "try_again")] if try_again else []
        keys += [("y", "Copy", "copy")] if answered else []
        keys += [("h", "Show" if self.turn.hidden else "Hide", "hide"), ("d", "Delete", "delete")]
        self._keys.update(_hint(*keys))


class Conversation(VerticalScroll):
    """The conversation: the chat's turns, the turn in progress, and short notes.

    Parameters
    ----------
    send : Callable
        Takes each change the user asks for, such as ``LiveInput.send``.
    hold_mic : Callable
        Called with True when a line opens in the editor, and False when it closes, so the
        mic is off while the user edits.
    editor : str, optional
        The command Ctrl+E hands a line being edited to. ``vi`` by default.
    **kwargs : Any
        Passed to ``VerticalScroll``.

    Notes
    -----
    The app tells it what happened and it keeps the rest to itself, including which widget
    is the reply being written and which turn is selected, so the app holds no widget state
    for it. While the newest turn is selected, a new turn is selected as it arrives, so the
    pane follows the chat; selecting an older turn stops that until End.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("k,up", "move(-1)", "Move", show=False),
        Binding("j,down", "move(1)", "Move", key_display="j/k"),
        Binding("g,home", "first", "First", show=False),
        Binding("G,end", "newest", "Newest", show=False),
        Binding("e", "edit", "Edit"),
        Binding("E", "edit_message", "Edit my message", show=False),
        Binding("r", "try_again", "Try again"),
        Binding("y", "copy", "Copy", show=False),
        Binding("h", "hide", "Hide or show", show=False),
        Binding("d,delete", "delete", "Delete", show=False),
        Binding("z", "undo", "Undo"),
        Binding("question_mark", "app.keys", "Keys", show=False),
        Binding("escape,tab", "leave", "Back to typing"),
    ]

    def __init__(
        self,
        *,
        send: Callable[[ChatCommand], None],
        hold_mic: Callable[[bool], None],
        editor: str = "vi",
        show_cues: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._editor_command = editor
        self._show_cues = show_cues
        self._send = send
        self._hold_mic = hold_mic
        self._editor: TurnEditor | None = None
        # The turn to select when the pane is next focused: the one an editor was closed on,
        # or the one clicked.
        self._focus_turn: str | None = None
        self._user: Bubble | None = None
        self._reply: Bubble | None = None
        self._reply_words = ""
        self._reply_text = ""  # the reply so far, cues and all, for FISH_VOICE_SHOW_CUES
        # The user stopped the reply's voice: it is shown whole as the model writes on.
        self._voice_stopped = False
        # Characters of the reply heard so far while it plays; None shows it all as heard.
        self._heard: int | None = None
        self._pending: Bubble | None = None
        self._expiry: Timer | None = None
        self._chat_id: str | None = None
        self._rows: dict[str, TurnRow] = {}
        self._order: list[str] = []
        self._selected: str | None = None
        self._fade_queued = False
        # A turn is in progress: from its line until the record that holds it.
        self._busy = False

    @property
    def selected(self) -> Turn | None:
        """The selected turn, if any."""
        row = None if self._selected is None else self._rows.get(self._selected)
        return None if row is None else row.turn

    @property
    def can_try_again(self) -> bool:
        """Whether the newest turn's reply can be tried again now."""
        return self._try_again_target() is not None

    def _try_again_target(self) -> Turn | None:
        row = self._rows.get(self._order[-1]) if self._order else None
        turn = None if row is None else row.turn
        if self._busy or turn is None or turn.reply is None or turn.hidden:
            return None
        return turn

    @property
    def _following(self) -> bool:
        return not self._order or self._selected in (None, self._order[-1])

    def show_record(self, shown: ChatShown) -> None:
        """Draw the chat's record, in place of the turn in progress.

        Parameters
        ----------
        shown : ChatShown
            The record as the session holds it now. Another chat's record clears the pane.

        Notes
        -----
        Rows already drawn are updated where they stand, so notes stay where they were.
        A new row goes where the turn in progress was drawn, or beside its neighbour.
        """
        editor = self._editor
        if editor is not None and (
            shown.chat_id != self._chat_id or editor.turn_id not in {t.id for t in shown.turns}
        ):
            self._close_editor()  # its turn is gone
        if shown.chat_id != self._chat_id:
            self._chat_id = shown.chat_id
            self._stop_pending()
            self.remove_children()
            self._rows, self._user, self._reply, self._selected = {}, None, None, None
        self._busy = False
        following = self._following
        ids = [turn.id for turn in shown.turns]
        for turn_id in set(self._rows) - set(ids):
            self._rows.pop(turn_id).remove()
        previous: TurnRow | None = None
        for turn in shown.turns:
            row = self._rows.get(turn.id)
            if row is not None:
                row.show(turn)
            else:
                row = self._rows[turn.id] = TurnRow(turn, show_cues=self._show_cues)
                self._mount_row(row, previous)
            previous = row
        for live in (self._user, self._reply):
            if live is not None:
                live.remove()
        self._user = self._reply = None
        self._order = ids
        if self._selected not in self._rows:
            self._selected = None
        if self.has_focus and following and ids:
            self._selected = ids[-1]
        self._mark_selected()
        self.refresh_bindings()

    def _mount_row(self, row: TurnRow, previous: TurnRow | None) -> None:
        if self._user is not None:
            self.mount(row, before=self._user)
        elif previous is not None:
            self.mount(row, after=previous)
        elif self.children:
            self.mount(row, before=0)
        else:
            self.mount(row)

    def on_mount(self) -> None:
        """Fade the messages again whenever the pane scrolls."""
        self.watch(self, "scroll_y", self._queue_fade, init=False)

    def on_resize(self) -> None:
        """Fade the messages again when the pane or its content changes size."""
        self._queue_fade()

    def on_blur(self) -> None:
        """Fade the selected turn like the others once the pane is left."""
        self._queue_fade()

    def _queue_fade(self) -> None:
        if not self._fade_queued:
            self._fade_queued = True
            self.call_later(self._fade)

    def _fade(self) -> None:
        # Only the rows in view are faded; a row scrolled into view is faded then.
        self._fade_queued = False
        height = self.scrollable_content_region.height
        if not height:
            return
        top = self.scroll_offset.y
        shown = self._selected if self.has_focus_within else None
        editing = None if self._editor is None else self._editor.turn_id
        for child in self.children:
            if not child.display:
                continue
            region = child.virtual_region
            start, end = max(0, region.y - top), min(height, region.bottom - top)
            if end <= start:
                continue
            opacity = fade_at((start + end) / 2 / height)
            if isinstance(child, TurnRow):
                full = child.turn.id in (shown, editing)
                child.fade(1.0 if full else opacity)
            elif isinstance(child, Bubble):
                child.fade(opacity)
            else:
                child.styles.opacity = opacity

    def follow(self) -> None:
        """Scroll to the newest line, unless the user is looking through older turns."""
        if not self.has_focus or self._following:
            self.scroll_end(animate=False)

    def on_focus(self) -> None:
        """Select the newest turn whenever the pane is focused, or go back to an open editor."""
        if self._editor is not None:
            self._editor.focus_text()
            return
        focus_turn, self._focus_turn = self._focus_turn, None
        if focus_turn in self._rows:
            self._select(focus_turn)  # the turn just edited, or clicked, stays selected
        elif self._order:
            self._select(self._order[-1])

    def _select(self, turn_id: str | None) -> None:
        self._selected = turn_id
        self._mark_selected()
        self.show_selected()
        self.refresh_bindings()

    def show_selected(self) -> None:
        """Scroll the selected turn fully into view, its action hint or editor included.

        Notes
        -----
        Selecting a turn shows its action hint, and an editor makes it taller, so the row
        grows once the pane is laid out again. The row calls this again when it does, or
        the hint would stay cut off under the bottom edge.
        """
        row = None if self._selected is None else self._rows.get(self._selected)
        if row is not None and row.is_attached:
            self.scroll_to_widget(row, animate=False, immediate=True)

    def _mark_selected(self) -> None:
        self._queue_fade()
        target = self._try_again_target()
        for turn_id, row in self._rows.items():
            row.set_class(turn_id == self._selected, "selected")
            if turn_id == self._selected:
                row.show_keys(
                    resend=not self._busy,
                    try_again=target is not None and target.id == turn_id,
                )

    def focus_on_click(self) -> bool:
        """Leave focus to ``on_click``, which selects the turn clicked rather than the newest.

        Returns
        -------
        bool
            Always False.
        """
        return False

    async def on_click(self, event: Click) -> None:
        """Select a recorded turn that is clicked, and act on a turn already selected.

        Parameters
        ----------
        event : Click
            The click. On an item of the action hint it runs that action. On a bubble of the
            selected turn it opens the reply (``e``) or the user's line (``E``) in the editor.
            The turn in progress and an open editor take no clicks.
        """
        widget = event.widget
        if widget is None or self._editor is not None:
            return
        row = next((n for n in widget.ancestors_with_self if isinstance(n, TurnRow)), None)
        if row is None or row.turn.id not in self._rows:
            return
        event.stop()
        action = event.style.meta.get(_ACTION_META)
        if isinstance(action, str):
            if self.check_action(action, ()):
                await self.run_action(action)
            return
        bubble = next((n for n in widget.ancestors_with_self if isinstance(n, Bubble)), None)
        was_selected = self.has_focus and self._selected == row.turn.id
        if not self.has_focus:
            self._focus_turn = row.turn.id
            self.focus()
        self._select(row.turn.id)
        if not was_selected or bubble is None:
            return
        if bubble.has_class("ai"):
            self.action_edit()
        elif self.check_action("edit_message", ()):
            self.action_edit_message()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Offer only the changes that apply to the selected turn.

        Parameters
        ----------
        action : str
            The action's name.
        parameters : tuple
            Its parameters.

        Returns
        -------
        bool or None
            False hides a key that does not apply now, and lets it go on to the app.
        """
        del parameters
        turn = self.selected
        if action in ("edit", "copy"):
            return turn is not None and turn.reply is not None
        if action in ("hide", "delete"):
            return turn is not None
        if action == "edit_message":
            return turn is not None and not self._busy
        if action == "try_again":
            target = self._try_again_target()
            return turn is not None and target is not None and target.id == turn.id
        return True

    def action_move(self, step: int) -> None:
        """Select the turn ``step`` after the selected one, or the newest when none is.

        Parameters
        ----------
        step : int
            -1 for the turn before, 1 for the turn after.
        """
        if not self._order:
            return
        if self._selected not in self._order:
            self._select(self._order[-1])
            return
        index = self._order.index(self._selected) + step
        self._select(self._order[min(len(self._order) - 1, max(0, index))])

    def action_first(self) -> None:
        """Select the first turn of the chat."""
        if self._order:
            self._select(self._order[0])

    def action_newest(self) -> None:
        """Select the newest turn, and follow new turns as they arrive."""
        if self._order:
            self._select(self._order[-1])
        self.scroll_end(animate=False)

    def action_leave(self) -> None:
        """Go back to typing."""
        self.screen.focus_next(Input)

    def action_edit(self) -> None:
        """Rewrite the selected reply in place, as it is heard."""
        turn = self.selected
        if turn is not None and turn.reply is not None:
            self._open_editor(turn, "reply", spoken(turn.reply.content))

    def action_edit_message(self) -> None:
        """Rewrite the user's line of the selected turn in place, then answer it afresh."""
        turn = self.selected
        if turn is not None and not self._busy:
            self._open_editor(turn, "message", turn.user)

    @property
    def editing(self) -> bool:
        """Whether a line is open in the editor."""
        return self._editor is not None

    def _open_editor(self, turn: Turn, kind: EditKind, text: str) -> None:
        self._close_editor()
        row = self._rows.get(turn.id)
        if row is None:
            return
        self._editor = TurnEditor(turn.id, kind, text, editor=self._editor_command)
        row.open_editor(self._editor)
        self._hold_mic(True)
        self.refresh_bindings()

    def _close_editor(self) -> None:
        editor, self._editor = self._editor, None
        if editor is None:
            return
        row = self._rows.get(editor.turn_id)
        if row is not None:
            row.close_editor()
        editor.remove()
        self._hold_mic(False)
        self._focus_turn = editor.turn_id
        self.focus()
        self.refresh_bindings()

    def on_turn_editor_cancelled(self, event: TurnEditor.Cancelled) -> None:
        """Close the editor and keep the line as it was."""
        event.stop()
        self._close_editor()

    def on_turn_editor_saved(self, event: TurnEditor.Saved) -> None:
        """Send the change the editor holds, unless it is blank, then close it."""
        event.stop()
        row = self._rows.get(event.editor.turn_id)
        turn = None if row is None else row.turn
        text = event.text.strip()
        if turn is None:
            self._close_editor()
            return
        if not text:
            refused = (
                "A message cannot be blank. Delete the turn instead."
                if event.editor.kind == "message"
                else "A reply cannot be blank. Hide or delete the turn instead."
            )
            self.notify(refused, severity="warning")
            return
        self._close_editor()
        if event.editor.kind == "message":
            if text != turn.user:
                self._send(EditMessage(turn.id, text))
                self._busy = True
                self._mark_selected()
                self.refresh_bindings()
                self.notify("Message edited and sent again" + _UNDO_HINT)
        elif turn.reply is not None and text != spoken(turn.reply.content):
            self._send(EditReply(turn.id, _with_lead_cue(turn.reply.content, text)))
            self.notify("Reply edited" + _UNDO_HINT)

    def action_try_again(self) -> None:
        """Answer the selected turn's line again, in place of its reply."""
        if self.check_action("try_again", ()):
            self.try_again()

    def try_again(self) -> None:
        """Answer the newest turn's line again, in place of its reply. ``z`` brings it back."""
        turn = self._try_again_target()
        if turn is None:
            return
        self._send(TryAgain(turn.id))
        self._busy = True
        self._mark_selected()
        self.refresh_bindings()
        self.notify("Trying again" + _UNDO_HINT)

    def action_copy(self) -> None:
        """Copy the selected reply as it is heard, without its cues."""
        turn = self.selected
        if turn is not None and turn.reply is not None:
            self.app.copy_to_clipboard(spoken(turn.reply.content))
            self.notify("Copied")

    def action_hide(self) -> None:
        """Hide the selected turn from the model, or show it again."""
        turn = self.selected
        if turn is not None:
            self._send(SetHidden(turn.id, hidden=not turn.hidden))
            done = "shown to AI again" if turn.hidden else "hidden from AI"
            self.notify(f"Message {done}{_UNDO_HINT}")

    def action_delete(self) -> None:
        """Remove the selected turn from the chat, and select the one after it."""
        turn = self.selected
        if turn is None:
            return
        index = self._order.index(turn.id)
        rest = self._order[index + 1 :] or self._order[:index][-1:]
        self._send(DeleteTurn(turn.id))
        self._select(rest[0] if rest else None)
        self.notify("Message deleted" + _UNDO_HINT)

    def action_undo(self) -> None:
        """Reverse the last change to the chat."""
        self._send(Undo())

    def show_words(self, text: str) -> None:
        """Show what the user has said so far, dim, on the line that is about to become their words.

        Parameters
        ----------
        text : str
            Everything recognised in the turn up to now. Each call replaces the last.

        Notes
        -----
        The line is added with the first words, and goes away by itself if no line follows
        them, as when the recogniser drops the turn as noise. Blank text adds nothing.
        """
        words = printable(text).strip()
        if not words:
            return
        content = Content(words)
        if self._pending is None:
            self._pending = self._bubble("you", content, "pending")
            self.follow()
        else:
            self._pending.update(content)
        if self._expiry is not None:
            self._expiry.stop()
        self._expiry = self.set_timer(_HEARING_HOLD_S, self._drop_pending)

    def _stop_pending(self) -> Bubble | None:
        pending, self._pending = self._pending, None
        if self._expiry is not None:
            self._expiry.stop()
        self._expiry = None
        return pending

    def _drop_pending(self) -> None:
        pending = self._stop_pending()
        if pending is not None:
            pending.remove()

    def add_user(self, text: str) -> None:
        """Add a line the user said or typed. The reply that follows starts fresh.

        If the words so far were showing, their line becomes this line where it stands.

        Parameters
        ----------
        text : str
            The line.
        """
        self._reply, self._reply_words, self._voice_stopped = None, "", False
        self._reply_text = ""
        self._heard = None
        self._busy = True
        self._mark_selected()
        self.refresh_bindings()
        content = Content(printable(text))
        pending = self._stop_pending()
        if pending is None and self._open_line() == text:
            return  # a line answered again: the record already shows it
        if pending is None:
            self._user = self._bubble("you", content)
        else:
            pending.remove_class("pending")
            pending.update(content)
            self._user = pending

    def _open_line(self) -> str | None:
        row = self._rows.get(self._order[-1]) if self._order else None
        if row is None or row.turn.reply is not None or row.turn.hidden:
            return None
        return row.turn.user

    def add_note(self, text: str) -> None:
        """Add a dim status line, such as a retry.

        Parameters
        ----------
        text : str
            The note.
        """
        self._add("note", Content.assemble((printable(text), "dim")))

    def show_reply(self, text: str) -> None:
        """Show the reply so far as it is heard, adding its line on the first call.

        Parameters
        ----------
        text : str
            The reply so far, cues and all. They are left out of what is shown, unless
            ``FISH_VOICE_SHOW_CUES`` is on.
        """
        # On one line, as the record keeps it, so the bubble keeps its shape once recorded.
        self._reply_words = " ".join(spoken(_settled(text)).split())
        self._reply_text = " ".join(_settled(text).split())
        if self._reply is None and not self._reply_words:
            return
        content = self._reply_content()
        if self._reply is None:
            self._reply = self._bubble("ai", content)
        else:
            self._reply.update(content)

    def _reply_content(self) -> Content:
        words, heard = self._reply_words, self._heard
        if self._show_cues:
            if heard is None or self._voice_stopped:
                return marked(self._reply_text)
            return marked(self._reply_text, heard_words(words, heard))
        if heard is None or self._voice_stopped:
            return Content.assemble(words)
        end = _heard_end(words, heard)
        return Content.assemble(words[:end], (words[end:], _UNHEARD))

    def show_heard(self, chars: int) -> None:
        """Show how much of the reply has been heard: the rest is dim until it plays.

        Parameters
        ----------
        chars : int
            Characters of the reply heard so far, its cues left out (``ReplyHeard``).
        """
        if self._voice_stopped:
            return  # what plays after a barge-in is not this reply's
        self._heard = chars
        if self._reply is not None:
            self._reply.update(self._reply_content())

    def end_playback(self) -> None:
        """Show the whole reply as heard: it has played to the end."""
        if self._heard is not None and not self._voice_stopped:
            self._heard = None
            if self._reply is not None:
                self._reply.update(self._reply_content())

    def stop_voice(self) -> None:
        """Show the reply in progress whole, when the user talks over it.

        Only its voice stopped: the model writes the rest, and it is shown and kept.
        """
        self._voice_stopped = True
        if self._reply is not None:
            self._reply.update(self._reply_content())

    def _add(self, role: str, content: Content) -> Static:
        message = Static(content, classes=f"message {role}")
        self.mount(message)
        return message

    def _bubble(self, side: Literal["you", "ai"], content: Content, classes: str = "") -> Bubble:
        bubble = Bubble(content, side=side, classes=f"message {classes}".strip())
        self.mount(bubble)
        return bubble
