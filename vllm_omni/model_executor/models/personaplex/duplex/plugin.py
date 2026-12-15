# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PersonaPlex full-duplex model plugin: engine policy and session policy in one class.

PersonaPlex is a pure-lockstep model. Engine policy is one 80 ms frame per
resumable Stage 0 append with greedy one-token decoding; session policy is
the bundled voice prompt and the persona text, resolved once at open into the
server-owned runtime configuration the worker replays as its prefill.
"""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import (
    DuplexAppendPlan,
    DuplexFence,
    DuplexOutputDecision,
)
from vllm_omni.engine.duplex.plugin import (
    DefaultDuplexModelSessionState,
    DuplexModelPlugin,
    DuplexRuntimeConfigError,
    EncodeAudio,
    reject_changed_runtime_value,
)
from vllm_omni.model_executor.common.duplex.payload import decode_pcm_f32le_payload
from vllm_omni.model_executor.models.personaplex.duplex.capabilities import personaplex_capabilities
from vllm_omni.model_executor.models.personaplex.duplex.config import (
    DEFAULT_PERSONA,
    DEFAULT_VOICE,
    FRAME_SIZE,
    SAMPLE_RATE,
)
from vllm_omni.model_executor.models.personaplex.duplex.data_plane import PersonaPlexDataPlaneSession
from vllm_omni.model_executor.models.personaplex.duplex.input import PersonaPlexPcmAppendBuffer
from vllm_omni.model_executor.models.personaplex.duplex.report import (
    client_events as report_client_events,
)
from vllm_omni.model_executor.models.personaplex.duplex.report import is_interesting, report_rows
from vllm_omni.model_executor.models.personaplex.duplex.steering import note_tokens, parse_command, window_plan

if TYPE_CHECKING:
    from vllm.config import ModelConfig

#: Runtime-config keys the server derives from the session fields; a client
#: cannot set them through ``extra_body``.
PRIVATE_RUNTIME_CONFIG_KEYS = frozenset(
    {
        "personaplex_prefill_slots",
        "personaplex_model_path",
        "personaplex_voice_prompt",
        "personaplex_persona",
        "personaplex_sampling",
        "personaplex_max_model_len",
        "personaplex_persona_initial",
    }
)
logger = init_logger(__name__)
#: How many Stage 0 outputs to describe in the log (PERSONAPLEX_REPORT_DEBUG), to check the report path on a GPU.
_DEBUG_REPORTS = [int(os.environ.get("PERSONAPLEX_REPORT_DEBUG", "0") or 0)]


def _describe(value: object) -> str:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return f"{type(value).__name__}{tuple(shape)}:{getattr(value, 'dtype', '')}"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}: {_describe(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}[{len(value)}]" + (f"<{_describe(value[0])}>" if value else "")
    return type(value).__name__
#: Live frames kept when a session's window is rebuilt (0 disables: the call ends at max_model_len).
WINDOW_KEEP_FRAMES = int(os.environ.get("PERSONAPLEX_WINDOW_KEEP_FRAMES", "1500"))


def text_sampling(extra_body: object) -> dict[str, float]:
    """``extra_body.sampling = {"temperature": 0.7, "top_k": 25, "seed": 7}`` for the text head; greedy when absent."""
    raw = extra_body.get("sampling") if isinstance(extra_body, Mapping) else None
    if raw is None:
        return {"temperature": 0.0, "top_k": 1}
    if not isinstance(raw, Mapping):
        raise DuplexRuntimeConfigError("PersonaPlex sampling must be an object", code="invalid_sampling")
    try:
        temperature = float(raw.get("temperature", 0.0))
        top_k = int(raw.get("top_k", 1 if temperature == 0 else 25))
        seed = None if raw.get("seed") is None else int(raw["seed"])
    except (TypeError, ValueError) as exc:
        raise DuplexRuntimeConfigError(f"PersonaPlex sampling is invalid: {exc}", code="invalid_sampling") from exc
    if not 0.0 <= temperature <= 2.0 or top_k < 1:
        raise DuplexRuntimeConfigError("PersonaPlex sampling needs 0 <= temperature <= 2 and top_k >= 1",
                                       code="invalid_sampling")
    return {"temperature": temperature, "top_k": top_k, "seed": seed}


@dataclass
class PersonaPlexSessionState(DefaultDuplexModelSessionState):
    """Per-session model state: the framework flags plus the 80 ms framing buffer."""

    audio_buffer: PersonaPlexPcmAppendBuffer = field(default_factory=PersonaPlexPcmAppendBuffer)


def voice_name(value: object) -> str:
    """A bundled ``.pt`` basename (``NATF2.pt``); paths are refused so the worker only reads the checkpoint."""
    voice = value if isinstance(value, str) and value else DEFAULT_VOICE
    path = PurePath(voice)
    if path.name != voice or path.suffix != ".pt" or any(part == ".." for part in path.parts):
        raise DuplexRuntimeConfigError("PersonaPlex voice must be a bundled .pt basename", code="invalid_voice")
    return voice


def persona_text(value: object) -> str:
    return str(value) if isinstance(value, str) and value else DEFAULT_PERSONA


def prefill_slot_count(runtime_config: Mapping[str, object]) -> int:
    raw = runtime_config.get("personaplex_prefill_slots", 0)
    try:
        return max(0, int(raw))  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError("personaplex_prefill_slots must be a non-negative integer") from exc


class PersonaPlexDuplexPlugin(DuplexModelPlugin):
    """PersonaPlex-owned sampling policy, append planning, session state and output projection."""

    plugin_id = "personaplex"
    private_runtime_config_keys = PRIVATE_RUNTIME_CONFIG_KEYS
    #: One codec frame: the runner keeps a model turn clocked with these when the client pauses.
    silence_continuation_samples = FRAME_SIZE
    silence_continuation_sample_rate_hz = SAMPLE_RATE

    def __init__(self, encode_audio: EncodeAudio) -> None:
        super().__init__(encode_audio)
        self.data_plane = PersonaPlexDataPlaneSession(encode_audio)
        # The prefill length depends only on (model, voice, persona); the
        # voice bundle and tokenizer are read once per distinct triple.
        self._prefill_slots: dict[tuple[str, str, str], int] = {}
        # Request prompt length per (session, epoch), for window rebuilds; bounded, oldest dropped.
        self._prompt_lens: OrderedDict[tuple[str, int], int] = OrderedDict()
        # Last frame reported to the client per Stage 0 request (reports can repeat on cumulative outputs).
        self._reported: OrderedDict[str, int] = OrderedDict()
        self._model_path: str | None = None
        self._id_to_piece = None
        self._prefill_lock = asyncio.Lock()

    # ---- engine policy (the resumable Stage 0 request) ----

    def configure_sampling_params(
        self,
        *,
        runtime_config: dict[str, object],
        defaults: tuple[object, ...],
    ) -> tuple[object, ...]:
        sampling = runtime_config.get("personaplex_sampling") or {"temperature": 0.0, "top_k": 1}
        if not defaults:
            return defaults
        configured = list(defaults)
        # The final (Code2Wav) request lives for the whole session. CUMULATIVE
        # output makes the output processor re-concatenate every earlier
        # waveform on each frame, so per-frame cost grows with session length.
        # PersonaPlexDataPlaneSession.audio_output_is_delta relies on this.
        final = configured[-1]
        if len(configured) > 1 and isinstance(final, SamplingParams):
            final = final.clone()
            final.output_kind = RequestOutputKind.DELTA
            configured[-1] = final
        stage0 = defaults[0]
        if isinstance(stage0, SamplingParams):
            # One temporal token per frame. The text head samples per session
            # (greedy unless extra_body.sampling); audio sampling is deploy-wide
            # (PERSONAPLEX_AUDIO_TEMPERATURE / _TOP_K, see the depformer).
            stage0 = stage0.clone()
            stage0.temperature = float(sampling["temperature"])
            stage0.top_k = int(sampling["top_k"])
            if sampling.get("seed") is not None:
                stage0.seed = int(sampling["seed"])
            stage0.max_tokens = 1
            configured[0] = stage0
        return tuple(configured)

    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        del session_config, sampling_params, turn_seq, final
        decode_pcm_f32le_payload(payload, sample_rate_hz=SAMPLE_RATE, exact_samples=FRAME_SIZE, model="PersonaPlex")
        normalized_payload = dict(payload)  # type: ignore[call-overload]
        # One scheduler slot per frame; the first append of an epoch also
        # carries the voice/persona prefill (a new epoch is a new Stage 0
        # request with fresh KV, so the worker replays it).
        first_append = seq <= 1
        prompt_slots = 1 + (prefill_slot_count(runtime_config) if first_append else 0)
        command = parse_command(normalized_payload)
        if command is not None:
            logger.info("PersonaPlex command session=%s seq=%s keys=%s", fence.session_id, seq, sorted(command))
        note = []
        if command is not None and not first_append:
            # A note's frames go ahead of this frame, inside the same append.
            from vllm_omni.model_executor.models.personaplex.duplex.stage0 import _cached_tokenizer

            note = note_tokens(command, _cached_tokenizer(str(runtime_config.get("personaplex_model_path", ""))))
            prompt_slots += len(note)
        replay = 0
        key = (fence.session_id, fence.epoch)
        max_model_len = int(runtime_config.get("personaplex_max_model_len", 0) or 0)
        swap = self._plan_context_swap(command, runtime_config, first_append=first_append, seq=seq,
                                       extra=prompt_slots, max_model_len=max_model_len)
        if swap is not None:
            runtime_config, replay, prompt_len = swap
            prompt_slots = prefill_slot_count(runtime_config) + replay + prompt_slots
        elif first_append or key not in self._prompt_lens:
            prompt_len = prompt_slots
        else:
            replay, prompt_len = window_plan(
                self._prompt_lens[key],
                extra=prompt_slots,
                prefill=prefill_slot_count(runtime_config),
                live_frames=seq - 1,
                max_model_len=max_model_len,
                keep=WINDOW_KEEP_FRAMES if max_model_len else 0,
            )
            if replay:
                prompt_slots = prefill_slot_count(runtime_config) + replay + prompt_slots
                logger.info("PersonaPlex window rebuild session=%s seq=%s replay=%s prompt=%s",
                            fence.session_id, seq, replay, prompt_len)
        self._prompt_lens[key] = prompt_len
        self._prompt_lens.move_to_end(key)
        while len(self._prompt_lens) > 4096:
            self._prompt_lens.popitem(last=False)
        # Only what the Stage 0 worker reads: the append identity and the PCM,
        # and the runtime config (voice, persona) for the first append's prefill.
        # The worker merges each update into the request's buffer.
        duplex: dict[str, object] = {
            "data_plane": True,
            "session_id": fence.session_id,
            "epoch": fence.epoch,
            "seq": seq,
            "payload": normalized_payload,
        }
        if first_append:
            duplex["runtime_config"] = dict(runtime_config)
        if note:
            duplex["personaplex_note"] = note
        buffer: dict[str, object] = {
            "request_id": request_id,
            "global_request_id": [fence.session_id],
            "duplex": duplex,
        }
        if replay:
            # The scheduler drops this request's KV and prefills the rebuilt prompt.
            duplex["personaplex_rebuild"] = replay
            duplex["runtime_config"] = dict(runtime_config)
            buffer["meta"] = {"replace_streaming_prompt": True}
        prompt: dict[str, object] = {
            "prompt_token_ids": [0] * prompt_slots,
            "model_intermediate_buffer": buffer,
        }
        if swap is not None:
            duplex["personaplex_context"] = True
            # Stored on the session only once the stage accepts this append (runtime_patch_for_submitted_prompt),
            # so later window rebuilds and epoch restarts keep the new prompt.
            prompt["personaplex_runtime_patch"] = {
                "personaplex_persona": runtime_config["personaplex_persona"],
                "personaplex_prefill_slots": runtime_config["personaplex_prefill_slots"],
            }
        return DuplexAppendPlan(prompt=prompt)

    def _plan_context_swap(
        self,
        command: Mapping[str, object] | None,
        runtime_config: dict[str, object],
        *,
        first_append: bool,
        seq: int,
        extra: int,
        max_model_len: int,
    ) -> tuple[dict[str, object], int, int] | None:
        """A ``{"context": {"instructions": ..., "replay_frames": N}}`` command: rebuild the request as
        voice + new persona + the last N frames + this frame. Returns (runtime_config, replay, prompt_len)."""
        raw = command.get("context") if command is not None else None
        if not isinstance(raw, Mapping) or first_append:
            return None
        persona = persona_text(raw.get("instructions"))
        try:
            want = int(raw.get("replay_frames", WINDOW_KEEP_FRAMES))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            want = WINDOW_KEEP_FRAMES
        from vllm_omni.model_executor.models.personaplex.duplex.stage0 import HISTORY_FRAMES, personaplex_prefill_slots

        model_path = str(runtime_config.get("personaplex_model_path", ""))
        voice = str(runtime_config.get("personaplex_voice_prompt", ""))
        cache_key = (model_path, voice, persona)
        slots = self._prefill_slots.get(cache_key)
        if slots is None:
            # Tokenizer and voice rows are cached after the session's first prefill: a tokenize, no file I/O.
            slots = personaplex_prefill_slots(model_path, voice, persona)
            self._prefill_slots[cache_key] = slots
        replay = max(1, min(want, seq - 1, HISTORY_FRAMES - 2))
        if max_model_len:
            replay = max(1, min(replay, max_model_len - slots - extra - 1))
            if slots + replay + extra + 1 > max_model_len:
                logger.warning("PersonaPlex context swap refused: prompt of %s slots does not fit %s",
                               slots, max_model_len)
                return None
        new_config = dict(runtime_config)
        new_config["personaplex_persona"] = persona
        new_config["personaplex_prefill_slots"] = slots
        logger.info("PersonaPlex context swap planned seq=%s prefill=%s replay=%s", seq, slots, replay)
        return new_config, replay, slots + replay + extra

    def runtime_patch_for_submitted_prompt(self, prompt: dict[str, object]) -> Mapping[str, object] | None:
        patch = prompt.pop("personaplex_runtime_patch", None)
        return patch if isinstance(patch, Mapping) else None

    # ---- per-frame reports (duplex/report.py) ----

    def _rows(self, stage_id: int, output: object) -> list:
        if stage_id != 0:
            return []
        from vllm_omni.model_executor.common.request_outputs import multimodal_output, unwrap_request_output

        inner, completion = unwrap_request_output(output)
        mm = multimodal_output(inner, completion)
        codes = mm.get("codes")
        if isinstance(codes, Mapping):
            codes = codes.get("audio")
        if codes is None:
            codes = mm.get("codes.audio")
        rows = report_rows(codes)
        if _DEBUG_REPORTS[0] > 0:
            _DEBUG_REPORTS[0] -= 1
            logger.info("PersonaPlex report debug: output=%s mm_keys=%s codes=%s rows=%s",
                        type(inner).__name__, {k: _describe(v) for k, v in mm.items()}, _describe(codes), rows[:3])
        return rows

    def project_intermediate_output(self, *, stage_id: int, output: object, context: object) -> bool:
        del context
        try:
            return is_interesting(self._rows(stage_id, output))
        except Exception:  # noqa: BLE001 - never break the audio path over a report
            logger.exception("PersonaPlex frame report could not be read")
            return False

    def client_events(self, *, stage_id: int, output: object, context: object) -> list[dict[str, object]] | None:
        """Client events from Stage 0's frame reports; None for other stages (projected as usual)."""
        del context
        if stage_id != 0:
            return None
        try:
            rows = self._rows(stage_id, output)
        except Exception:  # noqa: BLE001
            logger.exception("PersonaPlex frame report could not be read")
            return []
        request_id = getattr(output, "request_id", None) or ""
        last = self._reported.get(request_id, -1)
        rows = [r for r in rows if r[2] > last]
        if not rows:
            return []
        self._reported[request_id] = max(r[2] for r in rows)
        self._reported.move_to_end(request_id)
        while len(self._reported) > 4096:
            self._reported.popitem(last=False)
        return report_client_events(rows, self._piece)

    def _piece(self, token: int) -> str:
        if self._id_to_piece is None:
            if not self._model_path:
                return ""
            import sentencepiece

            from vllm_omni.model_executor.models.personaplex.duplex.stage0 import _tokenizer_path

            sp = sentencepiece.SentencePieceProcessor(str(_tokenizer_path(self._model_path)))
            self._id_to_piece = sp.id_to_piece
        try:
            return str(self._id_to_piece(int(token)))
        except Exception:  # noqa: BLE001 - an id outside the vocab
            return ""

    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, object],
        output: object,
    ) -> DuplexOutputDecision | None:
        # Always-clocked model: what the client hears comes from the final
        # stage data plane, never from a Stage 0 listen/speak decision.
        del stage_id, final_stage_id, segment_finished, segment_token_ids, segment_output_metadata, output
        return None

    # ---- session policy ----

    def create_session_state(self) -> PersonaPlexSessionState:
        return PersonaPlexSessionState()

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        return personaplex_capabilities(max_sessions=max_sessions)

    async def prepare_runtime_config(
        self, config: DuplexSessionConfig, *, model_config: ModelConfig | None
    ) -> dict[str, object]:
        self.validate_client_extra_body(config.extra_body)
        model_path = getattr(model_config, "model", None)
        if not isinstance(model_path, str) or not model_path:
            raise DuplexRuntimeConfigError("PersonaPlex model path is unavailable", code="model_path_unavailable")
        voice = voice_name(config.voice)
        persona = persona_text(config.instructions)
        prefill_slots = await self._prefill_slots_for(model_path, voice, persona)
        self._model_path = model_path
        return {
            "personaplex_model_path": model_path,
            "personaplex_voice_prompt": voice,
            "personaplex_persona": persona,
            # A context swap replaces personaplex_persona; session.update is checked against this one.
            "personaplex_persona_initial": persona,
            "personaplex_prefill_slots": prefill_slots,
            "personaplex_sampling": text_sampling(config.extra_body),
            # Stage 0's limit; PERSONAPLEX_MAX_MODEL_LEN overrides it if this config is another stage's.
            "personaplex_max_model_len": int(
                os.environ.get("PERSONAPLEX_MAX_MODEL_LEN") or getattr(model_config, "max_model_len", 0) or 0
            ),
        }

    async def _prefill_slots_for(self, model_path: str, voice: str, persona: str) -> int:
        key = (model_path, voice, persona)
        cached = self._prefill_slots.get(key)
        if cached is not None:
            return cached
        from vllm_omni.model_executor.models.personaplex.duplex.stage0 import personaplex_prefill_slots

        async with self._prefill_lock:
            cached = self._prefill_slots.get(key)
            if cached is not None:
                return cached
            try:
                # Reads the voice bundle and the tokenizer: off the orchestrator loop.
                slots = await asyncio.to_thread(personaplex_prefill_slots, model_path, voice, persona)
            except Exception as exc:
                raise DuplexRuntimeConfigError(
                    f"PersonaPlex voice/persona prefill could not be prepared: {exc}",
                    code="prefill_unavailable",
                ) from exc
            self._prefill_slots[key] = slots
            return slots

    def runtime_config_for_update(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
    ) -> dict[str, object]:
        self.validate_client_extra_body(config.extra_body)
        new_persona = persona_text(config.instructions)
        reject_changed_runtime_value(
            new_persona,
            current.get("personaplex_persona_initial", current.get("personaplex_persona")),
            message="PersonaPlex persona (instructions) cannot be changed after the session is created",
            code="persona_update_unsupported",
        )
        new_voice = voice_name(config.voice)
        reject_changed_runtime_value(
            new_voice,
            current.get("personaplex_voice_prompt"),
            message="PersonaPlex voice cannot be changed after the session is created",
            code="voice_update_unsupported",
        )
        runtime_config = deepcopy(dict(current))
        runtime_config["personaplex_voice_prompt"] = new_voice
        return runtime_config


__all__ = [
    "PRIVATE_RUNTIME_CONFIG_KEYS",
    "PersonaPlexDuplexPlugin",
    "PersonaPlexSessionState",
    "persona_text",
    "prefill_slot_count",
    "voice_name",
]
