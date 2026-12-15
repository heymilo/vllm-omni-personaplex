# SPDX-License-Identifier: Apache-2.0
"""PinnedRing (batched over slots) against NVIDIA's PinnedRingKVCache (PersonaPlex 16419a2), on CPU.

NVIDIA's class is loaded from a checkout of NVIDIA/personaplex at 16419a2 given by $PERSONAPLEX_NV_SRC (the
``moshi/moshi/modules/transformer.py`` file); the test is skipped without it.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
import torch

from vllm_omni.model_executor.models.personaplex.personaplex_pinned_ring import PinnedRing

NV = os.environ.get("PERSONAPLEX_NV_SRC")


def _load_nvidia():
    path = Path(NV) / "moshi" / "moshi" / "modules" / "transformer.py"
    src = path.read_text()
    # Keep only the two cache classes and their helpers: the module's own imports pull in the whole package.
    start = src.index("@dataclass\nclass KVCacheResult") if "@dataclass\nclass KVCacheResult" in src else src.index("class KVCacheResult")
    end = src.index("@dataclass\nclass _MHAState")
    body = src[start:end]
    mod = types.ModuleType("nv_cache")
    prelude = ("import math\nimport typing as tp\nfrom dataclasses import dataclass\nimport torch\n"
               "def torch_compile_lazy(f):\n    return f\n")
    exec(compile(prelude + body, str(path), "exec"), mod.__dict__)
    return mod


pytestmark = pytest.mark.skipif(not NV, reason="set PERSONAPLEX_NV_SRC to a NVIDIA/personaplex checkout at 16419a2")


@pytest.mark.parametrize("capacity,prompt,steps", [(32, 7, 100), (64, 20, 300), (16, 0, 60)])
def test_matches_nvidia_per_row(capacity: int, prompt: int, steps: int):
    torch.manual_seed(0)
    nv = _load_nvidia()
    H, D, S = 2, 8, 3
    max_pinned = capacity - 4
    ours = PinnedRing(S, H, D, capacity, max_pinned, device="cpu", dtype=torch.float64)
    refs = [nv.PinnedRingKVCache(1, H, D, capacity, max_pinned, 10_000.0, device="cpu", dtype=torch.float64)
            for _ in range(S)]
    # Different prompt lengths per row; row 2 starts later (slots are independent).
    prompts = [prompt, max(0, prompt - 3), prompt + 2 if prompt else 0]
    for s in range(S):
        k = torch.randn(1, H, prompts[s], D, dtype=torch.float64)
        v = torch.randn(1, H, prompts[s], D, dtype=torch.float64)
        if prompts[s]:
            refs[s].complete(k, v)
            ours.write(torch.tensor([s]), k, v)
            refs[s].pin(prompts[s])
            ours.pin(s, prompts[s])
    rows = torch.arange(S)
    for step in range(steps):
        k = torch.randn(S, H, 1, D, dtype=torch.float64)
        v = torch.randn(S, H, 1, D, dtype=torch.float64)
        ours.write(rows, k, v)
        ours.reencode(rows)
        got_pos = ours.positions(rows)
        for s in range(S):
            want = refs[s].complete(k[s:s + 1], v[s:s + 1])
            assert torch.equal(got_pos[s], want.positions), (step, s)
            assert torch.allclose(ours.cache[0, s], want.keys[0]), (step, s, "keys")
            assert torch.allclose(ours.cache[1, s], want.values[0]), (step, s, "values")


def test_attention_matches_moshi_mask():
    """Our attend() == moshi's mask + SDPA over NVIDIA's cache, past the wrap."""
    torch.manual_seed(1)
    nv = _load_nvidia()
    H, D, C, P = 2, 8, 24, 6
    ours = PinnedRing(1, H, D, C, C - 2, device="cpu", dtype=torch.float64)
    ref = nv.PinnedRingKVCache(1, H, D, C, C - 2, 10_000.0, device="cpu", dtype=torch.float64)
    k = torch.randn(1, H, P, D, dtype=torch.float64)
    v = torch.randn(1, H, P, D, dtype=torch.float64)
    ref.complete(k, v); ours.write(torch.tensor([0]), k, v)  # noqa: E702
    ref.pin(P); ours.pin(0, P)  # noqa: E702
    for step in range(80):
        k = torch.randn(1, H, 1, D, dtype=torch.float64)
        v = torch.randn(1, H, 1, D, dtype=torch.float64)
        q = torch.randn(1, H, 1, D, dtype=torch.float64)
        res = ref.complete(k, v)
        ours.write(torch.tensor([0]), k, v)
        ours.reencode(torch.tensor([0]))
        pos_q = P + step
        delta = pos_q - res.positions.view(1, -1)
        mask = (res.positions.view(1, -1) >= 0) & (delta >= 0) & (delta < C)
        want = torch.nn.functional.scaled_dot_product_attention(q, res.keys, res.values, attn_mask=mask)
        got = ours.attend(torch.tensor([0]), q, context=C)
        assert torch.allclose(got, want), step
        assert torch.allclose(ours.attend_all(q, context=C), want), step


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_step_path_matches_nvidia():
    """PinnedAttention over a flattened batch (prefill of one call + decodes of another) == NVIDIA per call."""
    from vllm_omni.model_executor.models.personaplex.personaplex_pinned_ring import PinnedAttention

    torch.manual_seed(2)
    nv = _load_nvidia()
    H, D, C = 2, 8, 20
    pa = PinnedAttention(num_layers=1, num_heads=H, head_dim=D,
                         settings={"context": C, "max_pinned": 12, "slots": 4},
                         max_period=10_000.0, device=torch.device("cpu"), dtype=torch.float64)
    refs = {1: nv.PinnedRingKVCache(1, H, D, C, 12, 10_000.0, device="cpu", dtype=torch.float64),
            3: nv.PinnedRingKVCache(1, H, D, C, 12, 10_000.0, device="cpu", dtype=torch.float64)}
    prompt = {1: 5, 3: 7}
    computed = {1: 0, 3: 0}

    def ref_attend(slot, q, k, v):
        res = refs[slot].complete(k, v)
        T = q.shape[2]
        end = int(refs[slot].end_offset.item())
        pos_q = (end - T + torch.arange(T)).view(-1, 1)
        delta = pos_q - res.positions.view(1, -1)
        mask = (res.positions.view(1, -1) >= 0) & (delta >= 0) & (delta < C)
        return torch.nn.functional.scaled_dot_product_attention(q, res.keys, res.values, attn_mask=mask)

    for step in range(60):
        # step 0: slot 1 prefills its prompt + 1 frame; slot 3 starts at step 4
        counts = {}
        for slot in (1, 3):
            if slot == 3 and step < 4:
                continue
            counts[slot] = prompt[slot] + 1 if computed[slot] == 0 else 1
        segs, first = [], 0
        for slot, n in counts.items():
            segs.append((slot, first, n, computed[slot], prompt[slot]))
            first += n
        N = first
        q = torch.randn(N, H * D, dtype=torch.float64)
        k = torch.randn(N, H * D, dtype=torch.float64)
        v = torch.randn(N, H * D, dtype=torch.float64)
        pa.begin_step(segs)
        got = pa.attend(0, q, k, v)
        pa.end_step()
        for slot, f, n, _, _ in segs:
            tq = q[f:f + n].view(n, H, D).transpose(0, 1).unsqueeze(0)
            tk = k[f:f + n].view(n, H, D).transpose(0, 1).unsqueeze(0)
            tv = v[f:f + n].view(n, H, D).transpose(0, 1).unsqueeze(0)
            want = ref_attend(slot, tq, tk, tv)
            if computed[slot] == 0:
                refs[slot].pin(prompt[slot])        # LMGen pins right after the prompt
            assert torch.allclose(got[f:f + n], want[0].transpose(0, 1).reshape(n, H * D)), (step, slot)
            computed[slot] += n
