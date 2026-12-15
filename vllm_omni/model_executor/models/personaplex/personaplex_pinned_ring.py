# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NVIDIA's system-prompt pinning (PersonaPlex 16419a2, ``moshi/modules/transformer.py::PinnedRingKVCache``) for the
temporal transformer, batched over duplex session slots.

One ring of ``capacity`` frames per (layer, slot). Once ``pin(slot, n)`` is called:

* slots ``[0, n)`` hold the pinned prefix (voice + system prompt). Every step their keys are re-encoded from a saved
  copy so the prefix sits immediately before the oldest live entry: at positions ``[E - C, E - C + n)`` once the ring
  has wrapped, ``E`` being the frames seen so far. Every pinned key stays within ``C - 1`` of the newest query, inside
  the attention context and the distance range seen in training. Before the wrap the shift is 0.
* slots ``[n, C)`` are a FIFO ring over the most recent ``C - n`` frames at their true positions.

With ``n == 0`` it is exactly moshi's ``RingKVCache``. Values carry no position and are never modified.

The attention mask is moshi's: ``pos_k >= 0 and 0 <= pos_q - pos_k < context``. This module only does the
bookkeeping and the attention for given rotated ``q``/``k`` (RoPE at absolute positions, interleaved, as moshi
``apply_rope``); it has no weights.

Everything per step is vectorized over rows with per-row ``end``/``n`` device tensors and static shapes.
"""

from __future__ import annotations

import math

import torch


def rotate_rope_keys(x: torch.Tensor, shift: torch.Tensor, max_period: float) -> torch.Tensor:
    """Move interleaved-RoPE vectors forward by ``shift`` positions (moshi ``_rotate_rope_keys``), per row.

    ``x`` is ``[R, H, T, D]``; ``shift`` is ``[R]`` (long). Angles are reduced modulo 2*pi in float64 so large shifts
    keep full precision, exactly as NVIDIA's code.
    """
    R, H, T, D = x.shape
    ds = torch.arange(D // 2, device=x.device, dtype=torch.float32)
    freqs = torch.exp(ds * (-math.log(max_period) * 2 / D))
    angle = torch.remainder(freqs.double().view(1, -1) * shift.double().view(-1, 1), 2 * math.pi)  # [R, D/2]
    rotr = torch.cos(angle).float().view(R, 1, 1, D // 2)
    roti = torch.sin(angle).float().view(R, 1, 1, D // 2)
    xp = x.view(R, H, T, D // 2, 2)
    xr, xi = xp[..., 0].float(), xp[..., 1].float()
    outr = xr * rotr - xi * roti
    outi = xr * roti + xi * rotr
    return torch.stack([outr.to(x.dtype), outi.to(x.dtype)], dim=-1).view(R, H, T, D)


class PinnedRing:
    """Per-layer pinned ring KV for ``slots`` sessions. Shapes follow moshi: cache ``[2, S, H, C, D]``."""

    def __init__(self, slots: int, num_heads: int, head_dim: int, capacity: int, max_pinned: int,
                 max_period: float = 10_000.0, device: torch.device | str = "cuda",
                 dtype: torch.dtype = torch.bfloat16):
        if not 0 < max_pinned < capacity:
            raise ValueError(f"max_pinned must be in (0, capacity={capacity}), got {max_pinned}")
        self.capacity, self.max_pinned, self.max_period = capacity, max_pinned, max_period
        self.cache = torch.zeros((2, slots, num_heads, capacity, head_dim), device=device, dtype=dtype)
        self.pinned_keys = torch.zeros((slots, num_heads, max_pinned, head_dim), device=device, dtype=dtype)
        self.end = torch.zeros(slots, device=device, dtype=torch.long)       # frames written per slot
        self.pinned_n = torch.zeros(slots, device=device, dtype=torch.long)
        self._slots = torch.arange(capacity, device=device, dtype=torch.long)
        self._pin_slots = torch.arange(max_pinned, device=device, dtype=torch.long)

    # ---- per-session control (host side, outside graphs) ----

    def reset(self, slot: int) -> None:
        self.end[slot] = 0
        self.pinned_n[slot] = 0

    def pin(self, slot: int, n: int) -> None:
        """Pin the first ``n`` frames of ``slot`` (call right after the prompt was written, before the wrap)."""
        end = int(self.end[slot].item())
        if n < 0 or n > self.max_pinned:
            raise ValueError(f"cannot pin {n} frames: at most {self.max_pinned} (PERSONAPLEX_MAX_PINNED_FRAMES)")
        if n > end:
            raise ValueError(f"cannot pin {n} frames, only {end} written")
        if end > self.capacity:
            raise ValueError(f"pin() must come before the ring wraps (end={end}, capacity={self.capacity})")
        if n:
            self.pinned_keys[slot, :, :n].copy_(self.cache[0, slot, :, :n])
        self.pinned_n[slot] = n

    # ---- per step ----

    def write(self, rows: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Append ``T`` frames to each of ``rows`` (``[R]`` slot ids); ``k``/``v`` are ``[R, H, T, D]``."""
        R, H, T, D = k.shape
        n = self.pinned_n[rows]                                                   # [R]
        ring = self.capacity - n
        abs_pos = self.end[rows].view(-1, 1) + torch.arange(T, device=k.device).view(1, -1)   # [R, T]
        idx = torch.where(abs_pos < n.view(-1, 1), abs_pos,
                          n.view(-1, 1) + torch.remainder(abs_pos - n.view(-1, 1), ring.view(-1, 1)))
        r = rows.view(-1, 1).expand(R, T)
        # cache[c, slot, h, idx] <- k/v[row, h, t]
        self.cache[0][r, :, idx] = k.permute(0, 2, 1, 3)
        self.cache[1][r, :, idx] = v.permute(0, 2, 1, 3)
        self.end[rows] += T

    def reencode(self, rows: torch.Tensor, width: int | None = None) -> None:
        """Re-encode the pinned prefix of ``rows`` right before their oldest ring entry (NVIDIA's per-step move).

        Only rows that have wrapped need it (the shift is 0 before), and only their first ``width`` slots (at
        least their pinned count); NVIDIA re-encodes all ``max_pinned`` slots of its single row every step.
        """
        width = self.max_pinned if width is None else min(width, self.max_pinned)
        if rows.numel() == 0 or width <= 0:
            return
        R = rows.numel()
        n = self.pinned_n[rows]
        shift = torch.clamp(self.end[rows] - self.capacity, min=0)
        head = self.cache[0][rows, :, :width]                                     # [R, H, W, D]
        rotated = rotate_rope_keys(self.pinned_keys[rows, :, :width], shift, self.max_period)
        keep = (self._pin_slots[:width].view(1, -1) < n.view(-1, 1)).view(R, 1, -1, 1)
        self.cache[0][rows, :, :width] = torch.where(keep, rotated, head)

    def positions(self, rows: torch.Tensor) -> torch.Tensor:
        """``[R, C]`` absolute position of every cache slot (-1 = empty), as moshi's ``complete`` returns them."""
        end = self.end[rows].view(-1, 1)
        n = self.pinned_n[rows].view(-1, 1)
        all_slots = self._slots.view(1, -1)
        C = self.capacity
        end_index = end % C
        delta = all_slots - end_index
        legacy = torch.where(delta <= 0, end + delta, end + delta - C)
        legacy = torch.where(all_slots >= end, torch.full_like(legacy, -1), legacy)
        ring = (C - n).clamp(min=1)
        shift = torch.clamp(end - C, min=0)
        last_rel = end - 1 - n
        rel = last_rel - torch.remainder(last_rel - (all_slots - n), ring)
        ring_pos = torch.where((all_slots >= n) & (rel >= 0), n + rel, torch.full_like(rel, -1))
        pinned_pos = torch.where(all_slots < n, all_slots + shift, ring_pos)
        return torch.where(n > 0, pinned_pos, legacy)

    def attend_all(self, q: torch.Tensor, context: int, scale: float | None = None) -> torch.Tensor:
        """One-frame attention for every slot at once (``q``: ``[S, H, 1, D]``), straight on the ring storage.

        No gather copy of the rings. Slots with nothing written are fully masked; their output is undefined and
        must be ignored by the caller.
        """
        S = q.shape[0]
        pos_k = self.positions_all().view(S, 1, 1, -1)
        pos_q = (self.end - 1).view(S, 1, 1, 1)
        delta = pos_q - pos_k
        mask = (pos_k >= 0) & (delta >= 0) & (delta < context)
        return torch.nn.functional.scaled_dot_product_attention(q, self.cache[0], self.cache[1], attn_mask=mask,
                                                                scale=scale)

    def positions_all(self) -> torch.Tensor:
        return self.positions(torch.arange(self.end.numel(), device=self.end.device))

    def attend(self, rows: torch.Tensor, q: torch.Tensor, context: int, scale: float | None = None) -> torch.Tensor:
        """Attention of ``q`` (``[R, H, T, D]``, the last ``T`` frames written to each row) over the rows' caches."""
        R, H, T, D = q.shape
        pos_k = self.positions(rows).view(R, 1, 1, -1)                            # [R, 1, 1, C]
        pos_q = (self.end[rows].view(-1, 1) - T + torch.arange(T, device=q.device).view(1, -1)).view(R, 1, T, 1)
        delta = pos_q - pos_k
        mask = (pos_k >= 0) & (delta >= 0) & (delta < context)
        keys = self.cache[0][rows]
        values = self.cache[1][rows]
        return torch.nn.functional.scaled_dot_product_attention(q, keys, values, attn_mask=mask, scale=scale)


# ---------------------------------------------------------------------------------------------------------------------
# Stage 0 integration: the temporal transformer's attention runs on these rings instead of vLLM's paged KV.
# ---------------------------------------------------------------------------------------------------------------------

import logging  # noqa: E402
import os  # noqa: E402

logger = logging.getLogger(__name__)


def pin_settings() -> dict | None:
    """``PERSONAPLEX_PIN=1`` turns pinned attention on. Context and pin size default to NVIDIA's (2048, 512)."""
    if os.environ.get("PERSONAPLEX_PIN", "0") != "1":
        return None
    return {
        "context": int(os.environ.get("PERSONAPLEX_PIN_CONTEXT", "2048")),
        "max_pinned": int(os.environ.get("PERSONAPLEX_PIN_MAX", "512")),
        "slots": int(os.environ.get("PERSONAPLEX_PIN_SLOTS", "24")),
    }


class StepPlan:
    """Which flattened tokens of this step belong to which slot: one segment per request, in batch order."""

    def __init__(self, segments: list[tuple[int, int, int]], device: torch.device):
        # (slot, first token index, token count); slot -1 = no live session (its tokens get zero output)
        self.segments = segments
        live = [s for s in segments if s[0] >= 0]
        self.decode = [s for s in live if s[2] == 1]
        self.multi = [s for s in live if s[2] > 1]
        self.decode_slots = torch.tensor([s[0] for s in self.decode], device=device, dtype=torch.long)
        self.decode_tokens = torch.tensor([s[1] for s in self.decode], device=device, dtype=torch.long)


class PinnedAttention:
    """All layers' rings plus the per-step plan. One instance per Stage 0 process (``ACTIVE``)."""

    def __init__(self, num_layers: int, num_heads: int, head_dim: int, settings: dict,
                 max_period: float, device: torch.device, dtype: torch.dtype):
        self.context = settings["context"]
        self.max_pinned = settings["max_pinned"]
        self.slots = settings["slots"]
        self.num_heads, self.head_dim = num_heads, head_dim
        self.rings = [PinnedRing(self.slots, num_heads, head_dim, self.context, self.max_pinned, max_period,
                                 device=device, dtype=dtype) for _ in range(num_layers)]
        self.plan: StepPlan | None = None
        self.device = device
        self._end = [0] * self.slots           # host mirror of frames written per slot (no device sync)
        self._pinned = [0] * self.slots        # host mirror of pinned frames per slot
        self._pending_pin: dict[int, int] = {}  # slot -> prompt frames to pin once written
        logger.info("PersonaPlex pinned attention: context=%s max_pinned=%s slots=%s layers=%s (%.1f GiB)",
                    self.context, self.max_pinned, self.slots, num_layers,
                    sum(r.cache.numel() + r.pinned_keys.numel() for r in self.rings) * r_bytes(dtype) / 2**30)

    # ---- host side, per step ----

    def begin_step(self, segments: list[tuple[int, int, int, int, int]]) -> None:
        """``segments``: (slot, first token, token count, computed tokens before this step, prompt frames to pin).

        A request whose computed count is 0 starts (or restarts, after a prompt swap) at position 0: its slot is
        reset and its prompt is pinned once written.
        """
        if self.plan is not None:  # the previous step had no sampling hook: close it first
            self.end_step()
        for slot, _, count, computed, pin in segments:
            if slot < 0:
                if count:
                    logger.warning("PersonaPlex pinned attention: %s tokens with no session slot get no attention",
                                   count)
                continue
            if computed == 0:
                for ring in self.rings:
                    ring.reset(slot)
                self._end[slot] = 0
                self._pinned[slot] = 0
                self._pending_pin.pop(slot, None)
                if 0 < pin <= self.max_pinned:
                    self._pending_pin[slot] = pin
                elif pin > self.max_pinned:
                    logger.warning("PersonaPlex prompt of %s frames exceeds PERSONAPLEX_PIN_MAX=%s: not pinned",
                                   pin, self.max_pinned)
            elif computed != self._end[slot]:
                logger.warning("PersonaPlex pinned ring out of step: slot %s has %s frames, request has %s",
                               slot, self._end[slot], computed)
            if self._end[slot] + count > self.context and self._end[slot] < self.context and count > 1:
                logger.warning("PersonaPlex multi-frame append wraps the ring (slot %s, %s + %s > %s)",
                               slot, self._end[slot], count, self.context)
        self.plan = StepPlan([(s, o, c) for s, o, c, _, _ in segments], self.device) if segments else None
        if self.plan is not None:
            # Decode rows whose ring has wrapped (after this step's frame) and that have a pinned prompt.
            wrapped = [s for s, _, _ in self.plan.decode if self._pinned[s] and self._end[s] + 1 > self.context]
            self.plan.wrapped_slots = torch.tensor(wrapped, device=self.device, dtype=torch.long)
            self.plan.wrapped_width = max((self._pinned[s] for s in wrapped), default=0)

    def end_step(self) -> None:
        """After the forward: advance the host mirror and pin prompts that are now fully written."""
        plan = self.plan
        self.plan = None
        if plan is None:
            return
        for slot, _, count in plan.segments:
            if slot >= 0:
                self._end[slot] += count
        for slot, n in list(self._pending_pin.items()):
            if self._end[slot] >= n:
                if self._end[slot] <= self.context:
                    for ring in self.rings:
                        ring.pin(slot, n)
                    self._pinned[slot] = n
                    logger.info("PersonaPlex pinned %s prompt frames (slot %s, live window %s)",
                                n, slot, self.context - n)
                del self._pending_pin[slot]

    def release(self, slot: int) -> None:
        for ring in self.rings:
            ring.reset(slot)
        self._end[slot] = 0
        self._pinned[slot] = 0
        self._pending_pin.pop(slot, None)

    # ---- per layer, inside the forward ----

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``q``/``k``/``v``: ``[N, H*D]`` flattened tokens, RoPE already applied at absolute positions."""
        plan = self.plan
        ring = self.rings[layer]
        H, D = self.num_heads, self.head_dim
        out = torch.zeros_like(q)
        if plan.decode:
            idx = plan.decode_tokens
            rows = plan.decode_slots
            qd = q.index_select(0, idx).view(-1, H, 1, D)
            kd = k.index_select(0, idx).view(-1, H, 1, D)
            vd = v.index_select(0, idx).view(-1, H, 1, D)
            ring.write(rows, kd, vd)
            if plan.wrapped_slots.numel():
                ring.reencode(plan.wrapped_slots, plan.wrapped_width)
            q_all = q.new_zeros((self.slots, H, 1, D))
            q_all.index_copy_(0, rows, qd)
            o = ring.attend_all(q_all, self.context)
            out.index_copy_(0, idx, o.index_select(0, rows).reshape(-1, H * D))
        for slot, first, count in plan.multi:
            sl = slice(first, first + count)
            rows = torch.tensor([slot], device=q.device)
            qm = q[sl].view(count, H, D).transpose(0, 1).unsqueeze(0)
            km = k[sl].view(count, H, D).transpose(0, 1).unsqueeze(0)
            vm = v[sl].view(count, H, D).transpose(0, 1).unsqueeze(0)
            ring.write(rows, km, vm)
            o = ring.attend(rows, qm, self.context)
            out[sl] = o[0].transpose(0, 1).reshape(count, H * D)
        return out


def r_bytes(dtype: torch.dtype) -> int:
    return torch.tensor([], dtype=dtype).element_size()


#: The Stage 0 process's pinned attention, set by the duplex runtime when PERSONAPLEX_PIN=1.
ACTIVE: PinnedAttention | None = None
