# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-session text steering for PersonaPlex: forced lines and holds.

Pure host logic, no torch, so it is testable without a GPU. The rules follow
personaplex-server's ``Engine`` (from the interview harness):

* ``say(text)``: the model picks *when* (PAD / EPAD / the line's next token),
  the line picks *what*. After EPAD the next token is forced. If the model
  stays on PAD for ``max_pad_wait`` frames, EPAD is forced to start the line.
  ``offer=True`` never forces the start.
* ``hold``: text is forced to PAD and the agent audio to silence.
* ``wait_line``: while no line is pending, text is kept on PAD (the model
  waits for the next forced line instead of improvising).
* ``mid_line_pad``: once a line has started, PAD frames allowed before its
  next word is forced (None: ``max_pad_wait``).

A client drives it with a ``personaplex`` object on ``input_audio_buffer.append``:
``{"say": "...", "line_id": "q3", "offer": false, "cancel": true, "hold": bool, "wait_line": bool,
"max_pad_wait": int, "mid_line_pad": int | null}``.

Line lifecycle events (``drain_events``) report a line with a ``line_id`` back to the client:
``started`` (its first token was chosen), ``done`` (its last token was chosen) and ``dropped``
(``cancelled``, ``replaced`` by a new line, or ``expired``: an offer the model did not take within
``max_pad_wait`` frames).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

PAD = 3
EPAD = 0


@dataclass
class TextConstraint:
    """What the next text token may be: exactly ``allowed`` (one entry means forced)."""

    allowed: tuple[int, ...]


@dataclass
class SessionSteering:
    max_pad_wait: int = 15
    mid_line_pad: int | None = None
    pending: deque[int] = field(default_factory=deque)
    hold: bool = False
    wait_line: bool = False
    line_started: bool = False
    after_epad: bool = False
    pad_wait: int = 0
    line_wait: int | None = None  # None: max_pad_wait; huge: only an offer
    offer: bool = False
    line_id: str | None = None
    events: list[dict[str, object]] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return self.hold or self.wait_line or bool(self.pending)

    def apply(self, command: Mapping[str, object], encode: Callable[[str], list[int]], frame: int = -1) -> None:
        text = command.get("say")
        new_line = isinstance(text, str) and bool(text.strip())
        if command.get("cancel") or new_line:
            if self.pending and self.line_id is not None:
                self._event("dropped", frame, reason="replaced" if new_line else "cancelled")
            self.pending.clear()
            self.after_epad, self.pad_wait, self.line_started = False, 0, False
            self.line_id = None
        if "hold" in command:
            self.hold = bool(command["hold"])
        if "wait_line" in command:
            self.wait_line = bool(command["wait_line"])
        if "max_pad_wait" in command:
            self.max_pad_wait = max(0, int(command["max_pad_wait"]))  # type: ignore[arg-type]
        if "mid_line_pad" in command:
            raw = command["mid_line_pad"]
            self.mid_line_pad = None if raw is None else max(0, int(raw))  # type: ignore[arg-type]
        if new_line:
            self.pending.extend(encode(text.strip()))
            self.after_epad, self.pad_wait, self.line_started = False, 0, False
            self.offer = bool(command.get("offer"))
            self.line_wait = 10**9 if self.offer else None
            line_id = command.get("line_id")
            # Integer ids (what the relay sends) are kept as ints: only those fit the frame-report columns.
            self.line_id = line_id if isinstance(line_id, int) or line_id is None else str(line_id)

    def constraint(self) -> TextConstraint | None:
        if self.hold:
            return TextConstraint((PAD,))
        if not self.pending:
            return TextConstraint((PAD,)) if self.wait_line else None
        nxt = self.pending[0]
        if self.after_epad:
            return TextConstraint((nxt,))
        if self.pad_wait >= self._pad_budget():
            return TextConstraint((EPAD,))
        return TextConstraint((PAD, EPAD, nxt))

    def _pad_budget(self) -> int:
        if self.line_wait is not None:
            return self.line_wait
        if self.line_started and self.mid_line_pad is not None:
            return self.mid_line_pad
        return self.max_pad_wait

    def advance(self, chosen: int, frame: int = -1) -> None:
        if not self.pending or self.hold:
            return
        if chosen == self.pending[0]:
            self.pending.popleft()
            if not self.line_started:
                self._event("started", frame)
            self.after_epad, self.pad_wait, self.line_started = False, 0, True
            if not self.pending:
                self._event("done", frame)
                self.line_id = None
        elif chosen == EPAD:
            self.after_epad = True
        else:
            self.pad_wait += 1
            if self.offer and not self.line_started and not self.after_epad and self.pad_wait >= self.max_pad_wait:
                # The model did not take the turn in time: an offer is dropped, never forced.
                self._event("dropped", frame, reason="expired")
                self.pending.clear()
                self.pad_wait, self.line_id = 0, None

    def _event(self, state: str, frame: int, reason: str | None = None) -> None:
        if self.line_id is None:
            return
        event: dict[str, object] = {"line_id": self.line_id, "state": state, "frame": frame}
        if reason is not None:
            event["reason"] = reason
        self.events.append(event)

    def drain_events(self) -> list[dict[str, object]]:
        out, self.events = self.events, []
        return out


def note_tokens(command: Mapping[str, object], encode: Callable[[str], list[int]]) -> list[int]:
    """Text frames of a mid-call note: ``{"note": "...", "note_tags": false, "note_pad": 0}``.

    Each token becomes one teacher-forced frame (silent agent, sine user, as in the
    start prompt); ``note_pad`` PAD frames follow. Notes take memory, not call time.
    """
    text = command.get("note")
    if not isinstance(text, str) or not text.strip():
        return []
    text = text.strip()
    if command.get("note_tags") and not text.startswith("<system>"):
        text = f"<system> {text} <system>"
    pad = max(0, int(command.get("note_pad", 0) or 0))  # type: ignore[arg-type]
    return list(encode(text)) + [PAD] * pad


def window_plan(prompt_len: int, *, extra: int, prefill: int, live_frames: int, max_model_len: int,
                keep: int) -> tuple[int, int]:
    """Plan one append on a session whose request holds ``prompt_len`` tokens.

    ``extra`` is this append's own tokens (the frame plus any note). Returns
    ``(replay_frames, new_prompt_len)``: replay 0 grows the prompt; replay > 0
    rebuilds it as start prompt + the last ``replay_frames`` committed frames +
    ``extra``, so a call never reaches ``max_model_len`` (NVIDIA's sliding window
    with the prompt pinned, done in steps instead of every frame).
    """
    grown = prompt_len + extra
    if keep <= 0 or grown + 1 <= max_model_len:  # +1: room for the step's sampled token
        return 0, grown
    replay = max(1, min(keep, live_frames))
    rebuilt = prefill + replay + extra
    if rebuilt + 1 > max_model_len:
        raise ValueError(f"PersonaPlex window does not fit: prompt {prefill} + keep {replay} + {extra} > {max_model_len}")
    return replay, rebuilt


def parse_command(payload: object) -> Mapping[str, object] | None:
    command = payload.get("personaplex") if isinstance(payload, Mapping) else None
    return command if isinstance(command, Mapping) else None


if __name__ == "__main__":
    # self-check: python steering.py
    enc = lambda text: [100 + len(w) for w in text.split()]  # noqa: E731
    s = SessionSteering(max_pad_wait=2)
    assert s.constraint() is None
    s.apply({"say": "hi there"}, enc)  # tokens 102, 105
    assert s.constraint().allowed == (PAD, EPAD, 102)
    s.advance(PAD); s.advance(PAD)  # noqa: E702
    assert s.constraint().allowed == (EPAD,)  # waited too long: start the line
    s.advance(EPAD)
    assert s.constraint().allowed == (102,)
    s.advance(102)
    assert s.constraint().allowed == (PAD, EPAD, 105)
    s.advance(105)
    assert s.constraint() is None and not s.active
    s.apply({"say": "x", "offer": True}, enc)
    s.max_pad_wait = 50
    for _ in range(49):
        s.advance(PAD)
    assert s.constraint().allowed == (PAD, EPAD, 101)  # an offer never forces the start
    s.max_pad_wait = 2
    s.apply({"hold": True}, enc)
    assert s.constraint().allowed == (PAD,) and s.active
    s.apply({"hold": False, "cancel": True}, enc)
    assert s.constraint() is None and not s.active
    s.apply({"wait_line": True}, enc)
    assert s.constraint().allowed == (PAD,) and s.active
    s.apply({"say": "a bb", "mid_line_pad": 1, "max_pad_wait": 5}, enc)  # 101, 102
    s.advance(EPAD); s.advance(101)  # noqa: E702
    s.advance(PAD)
    assert s.constraint().allowed == (EPAD,)  # mid-line budget (1) is tighter than max_pad_wait (5)
    s.apply({"cancel": True, "wait_line": False}, enc)
    assert not s.active
    assert note_tokens({"note": "ab c", "note_pad": 2}, enc) == [102, 101, PAD, PAD]
    assert note_tokens({"note": "x", "note_tags": True}, enc) == [108, 101, 108]
    assert note_tokens({"say": "x"}, enc) == []
    assert window_plan(100, extra=1, prefill=50, live_frames=50, max_model_len=200, keep=80) == (0, 101)
    assert window_plan(198, extra=1, prefill=50, live_frames=148, max_model_len=200, keep=80) == (0, 199)
    assert window_plan(199, extra=1, prefill=50, live_frames=149, max_model_len=200, keep=80) == (80, 131)
    assert window_plan(199, extra=1, prefill=50, live_frames=149, max_model_len=200, keep=0) == (0, 200)  # off
    assert parse_command({"personaplex": {"hold": True}}) == {"hold": True}
    assert parse_command({"audio": "..."}) is None
    # line events
    t = SessionSteering(max_pad_wait=3)
    t.apply({"say": "a bb", "line_id": "q1"}, enc, frame=10)  # 101, 102
    t.advance(EPAD, 11); t.advance(101, 12); t.advance(PAD, 13); t.advance(102, 14)  # noqa: E702
    assert t.drain_events() == [{"line_id": "q1", "state": "started", "frame": 12},
                                {"line_id": "q1", "state": "done", "frame": 14}]
    assert t.drain_events() == [] and not t.active
    t.apply({"say": "a", "line_id": "q2", "offer": True}, enc, frame=20)
    t.apply({"say": "bb", "line_id": "q3", "offer": True, "cancel": True}, enc, frame=21)
    for f in range(22, 25):
        t.advance(PAD, f)
    assert t.drain_events() == [{"line_id": "q2", "state": "dropped", "frame": 21, "reason": "replaced"},
                                {"line_id": "q3", "state": "dropped", "frame": 24, "reason": "expired"}]
    assert not t.pending
    t.apply({"say": "a", "line_id": "q4"}, enc, frame=30)
    t.apply({"cancel": True}, enc, frame=31)
    assert t.drain_events() == [{"line_id": "q4", "state": "dropped", "frame": 31, "reason": "cancelled"}]
    t.apply({"say": "a", "line_id": 7}, enc, frame=40)
    t.advance(101, 41)
    assert t.drain_events() == [{"line_id": 7, "state": "started", "frame": 41}, {"line_id": 7, "state": "done", "frame": 41}]
    t.apply({"say": "a"}, enc)  # no line_id: no events
    t.advance(101)
    assert t.drain_events() == []
    print("steering ok")
