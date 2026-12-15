# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-frame reports from Stage 0 to the client: the sampled text token and steering/context events.

Stage 0 runs in its own process and its multimodal output must be tensors, so each frame's report rides as extra
columns after the 8 agent codebooks in ``codes.audio`` (Stage 1 reads only the first 8). The frontend plugin decodes
the columns and emits client events:

* ``personaplex.text {frame, token, piece}`` for every non-PAD token (PAD frames are implicit);
* ``personaplex.line {line_id, state: started|done|dropped, reason?, frame}`` for lines sent with an integer
  ``line_id`` (cancel/replace drops are known to the client already and are not reported);
* ``personaplex.context {frame, prefill_frames}`` when a prompt swap took effect.

Pure host logic (no torch), so it is testable without a GPU.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

PAD = 3
REPORT_MAGIC = 0x5050
#: magic, text token, frame, line id, event bits, context prefill slots
REPORT_COLS = 6
CODEBOOKS = 8

EV_STARTED = 1
EV_DONE = 2
EV_EXPIRED = 4
EV_CONTEXT = 8


def encode_row(frame: int, line_events: Iterable[dict[str, object]], context_slots: int) -> list[int]:
    """Host part of one frame's report; column 1 (the text token) is filled on the device."""
    line, bits = -1, 0
    for event in line_events:
        state, reason = event.get("state"), event.get("reason")
        if state == "dropped" and reason != "expired":
            continue  # cancel / replace: the client knows
        line_id = event.get("line_id")
        if not isinstance(line_id, int):
            continue
        line = line_id
        bits |= {"started": EV_STARTED, "done": EV_DONE, "dropped": EV_EXPIRED}.get(str(state), 0)
    if context_slots > 0:
        bits |= EV_CONTEXT
    return [REPORT_MAGIC, 0, frame, line, bits, max(0, context_slots)]


def report_rows(codes: object) -> list[Sequence[int]]:
    """The report columns of every frame row in a Stage 0 ``codes.audio`` value (tensor, array or nested list)."""
    detach = getattr(codes, "detach", None)
    if callable(detach):
        codes = detach().cpu().tolist()
    elif hasattr(codes, "tolist"):
        codes = codes.tolist()  # type: ignore[union-attr]
    if not isinstance(codes, list) or not codes:
        return []
    rows = codes if isinstance(codes[0], list) else [codes]
    out = []
    for row in rows:
        if isinstance(row, list) and len(row) >= CODEBOOKS + REPORT_COLS and row[CODEBOOKS] == REPORT_MAGIC:
            out.append([int(v) for v in row[CODEBOOKS:CODEBOOKS + REPORT_COLS]])
    return out


def is_interesting(rows: Iterable[Sequence[int]]) -> bool:
    return any(r[1] != PAD or r[4] for r in rows)


def client_events(rows: Iterable[Sequence[int]], piece: Callable[[int], str]) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for _, token, frame, line, bits, slots in rows:
        if bits & EV_CONTEXT:
            events.append({"type": "personaplex.context", "frame": frame, "prefill_frames": slots})
        if token != PAD:
            events.append({"type": "personaplex.text", "frame": frame, "token": token, "piece": piece(token)})
        if line >= 0:
            if bits & EV_STARTED:
                events.append({"type": "personaplex.line", "line_id": line, "state": "started", "frame": frame})
            if bits & EV_DONE:
                events.append({"type": "personaplex.line", "line_id": line, "state": "done", "frame": frame})
            if bits & EV_EXPIRED:
                events.append({"type": "personaplex.line", "line_id": line, "state": "dropped",
                               "reason": "expired", "frame": frame})
    return events


if __name__ == "__main__":
    # self-check: python report.py
    row = encode_row(7, [{"line_id": 4, "state": "started", "frame": 7}, {"line_id": 4, "state": "done", "frame": 7},
                         {"line_id": 3, "state": "dropped", "reason": "replaced", "frame": 7}], 0)
    assert row == [REPORT_MAGIC, 0, 7, 4, EV_STARTED | EV_DONE, 0]
    row[1] = 812
    codes = [[1] * CODEBOOKS + row, [2] * CODEBOOKS + [REPORT_MAGIC, PAD, 8, -1, 0, 0], [5] * CODEBOOKS]
    rows = report_rows(codes)
    assert len(rows) == 2 and is_interesting(rows) and not is_interesting(rows[1:])
    ev = client_events(rows, lambda t: f"<{t}>")
    assert ev == [{"type": "personaplex.text", "frame": 7, "token": 812, "piece": "<812>"},
                  {"type": "personaplex.line", "line_id": 4, "state": "started", "frame": 7},
                  {"type": "personaplex.line", "line_id": 4, "state": "done", "frame": 7}], ev
    ctx = encode_row(9, [], 412)
    ctx[1] = PAD
    assert client_events(report_rows([[0] * CODEBOOKS + ctx]), str) == [
        {"type": "personaplex.context", "frame": 9, "prefill_frames": 412}]
    exp = encode_row(10, [{"line_id": 5, "state": "dropped", "reason": "expired", "frame": 10}], 0)
    exp[1] = PAD
    assert client_events(report_rows([[0] * CODEBOOKS + exp]), str)[0]["reason"] == "expired"
    assert report_rows(None) == [] and report_rows([]) == []
    print("report ok")
