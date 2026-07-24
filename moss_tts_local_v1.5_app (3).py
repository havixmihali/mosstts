# coding=utf-8
"""Realtime Web Audio app for MOSS-TTS Local Transformer v1.5."""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import os
import queue
import re
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import orjson
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
STREAMING_MODULE_DIR = REPO_ROOT / "moss_tts_local_v1.5"
if str(STREAMING_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(STREAMING_MODULE_DIR))

from streaming import (
    DEFAULT_CODEC_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_OUTPUT_DIR,
    StreamingRequest,
    StreamingRuntime,
    load_runtime,
    synthesize_stream,
)


torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

DEFAULT_UPLOAD_DIR = Path("outputs/moss_tts_local_v1_5_uploads")
DEFAULT_MAX_NEW_TOKENS = 7500
MODE_CLONE = "Clone"
MODE_CONTINUE = "Continuation"
MODE_CONTINUE_CLONE = "Continuation + Clone"
CONTINUATION_NOTICE = (
    "Continuation mode is active. Fill Reference Audio Transcript with the transcript of the reference audio."
)
ZH_TOKENS_PER_CHAR = 3.098411951313033
EN_TOKENS_PER_CHAR = 0.8673376262755219
REFERENCE_AUDIO_DIR = REPO_ROOT / "assets" / "audio"
EXAMPLE_TEXTS_JSONL_PATH = REPO_ROOT / "assets" / "text" / "moss_tts_example_texts.jsonl"
LANGUAGE_TAG_AUTO = "Auto (omit)"
LANGUAGE_TAG_CHOICES = [
    LANGUAGE_TAG_AUTO,
    "Chinese",
    "Cantonese",
    "English",
    "Arabic",
    "Czech",
    "Danish",
    "Dutch",
    "Finnish",
    "French",
    "German",
    "Greek",
    "Hebrew",
    "Hindi",
    "Hungarian",
    "Italian",
    "Japanese",
    "Korean",
    "Macedonian",
    "Malay",
    "Persian (Farsi)",
    "Polish",
    "Portuguese",
    "Romanian",
    "Russian",
    "Spanish",
    "Swahili",
    "Swedish",
    "Tagalog",
    "Thai",
    "Turkish",
    "Vietnamese",
]


def _parse_example_id(example_id: str) -> tuple[str, int] | None:
    matched = re.fullmatch(r"(zh|en)/(\d+)", (example_id or "").strip())
    if matched is None:
        return None
    return matched.group(1), int(matched.group(2))


def _resolve_reference_audio_path(language: str, index: int) -> Path | None:
    stem = f"reference_{language}_{index}"
    for ext in (".wav", ".mp3", ".m4a"):
        audio_path = REFERENCE_AUDIO_DIR / f"{stem}{ext}"
        if audio_path.exists():
            return audio_path
    return None


def build_example_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not EXAMPLE_TEXTS_JSONL_PATH.exists():
        return rows
    with open(EXAMPLE_TEXTS_JSONL_PATH, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            sample = orjson.loads(line)
            parsed = _parse_example_id(str(sample.get("id", "")))
            if parsed is None:
                continue
            language, index = parsed
            audio_path = _resolve_reference_audio_path(language, index)
            if audio_path is None:
                continue
            rows.append(
                {
                    "role": str(sample.get("role", "")).strip(),
                    "audio_path": str(audio_path),
                    "text": str(sample.get("text", "")).strip(),
                    "language": "Chinese" if language == "zh" else "English",
                }
            )
    return rows


EXAMPLE_ROWS = build_example_rows()


def _normalize_language(language_tag: str | None) -> str:
    value = (language_tag or "").strip()
    return "" if value == LANGUAGE_TAG_AUTO else value


def _safe_int(value: Any, *, default: int, minimum: int, maximum: int | None = None) -> int:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        parsed = int(default)
    parsed = max(int(minimum), parsed)
    if maximum is not None:
        parsed = min(int(maximum), parsed)
    return parsed


def _safe_float(value: Any, *, default: float, minimum: float, maximum: float | None = None) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = float(default)
    parsed = max(float(minimum), parsed)
    if maximum is not None:
        parsed = min(float(maximum), parsed)
    return parsed


def _decode_reference_path(path: str) -> str:
    decoded = str(path or "")
    for _ in range(2):
        next_decoded = unquote(decoded)
        if next_decoded == decoded:
            break
        decoded = next_decoded
    return decoded


def _pcm16le_bytes(waveform: torch.Tensor) -> bytes:
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    elif waveform.shape[0] > 2:
        waveform = waveform[:2]
    pcm = waveform.detach().cpu().to(torch.float32).clamp(-1.0, 1.0)
    pcm = (pcm * 32767.0).round().to(torch.int16)
    return pcm.transpose(0, 1).contiguous().numpy().tobytes()


class RuntimeManager:
    def __init__(
        self,
        *,
        model_dir: str,
        codec_dir: str,
        device: str,
        tts_device: str,
        codec_device: str,
        dtype: str,
        attn_implementation: str,
        codec_weight_dtype: str,
        codec_compute_dtype: str,
        warmup: bool,
    ) -> None:
        self.model_dir = str(model_dir)
        self.codec_dir = str(codec_dir)
        self.device = device
        self.tts_device = tts_device
        self.codec_device = codec_device
        self.dtype = dtype
        self.attn_implementation = attn_implementation
        self.codec_weight_dtype = codec_weight_dtype
        self.codec_compute_dtype = codec_compute_dtype
        self.warmup = bool(warmup)
        self._lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._runtime: StreamingRuntime | None = None
        self._loader_thread: threading.Thread | None = None
        self._state = "not_loaded"
        self._error: str | None = None
        self._load_started_at: float | None = None
        self._ready_at: float | None = None

    def _set_status(self, *, state: str, error: str | None = None) -> None:
        with self._status_lock:
            self._state = state
            self._error = error
            if state == "loading":
                self._load_started_at = time.time()
                self._ready_at = None
            elif state == "ready":
                self._ready_at = time.time()

    def status(self) -> dict[str, Any]:
        with self._status_lock:
            state = self._state
            error = self._error
            load_started_at = self._load_started_at
            ready_at = self._ready_at
        elapsed = None
        if load_started_at is not None:
            elapsed = max(0.0, (ready_at or time.time()) - load_started_at)
        return {
            "state": state,
            "error": error,
            "load_started_at": load_started_at,
            "ready_at": ready_at,
            "load_elapsed_seconds": elapsed,
            "model_dir": self.model_dir,
            "codec_dir": self.codec_dir,
            "device": self.device,
            "tts_device": self.tts_device,
            "codec_device": self.codec_device,
            "dtype": self.dtype,
            "requested_attn_implementation": self.attn_implementation,
            "attn_implementation": (
                self.attn_implementation
                if self._runtime is None
                else self._runtime.attn_implementation
            ),
            "codec_weight_dtype": (
                self.codec_weight_dtype
                if self._runtime is None
                else self._runtime.codec_weight_dtype
            ),
            "codec_compute_dtype": self.codec_compute_dtype,
            "n_vq": None if self._runtime is None else int(self._runtime.n_vq),
            "sample_rate": None if self._runtime is None else int(self._runtime.sample_rate),
        }

    def preload_async(self) -> None:
        with self._status_lock:
            if self._runtime is not None or self._state == "loading":
                return
            if self._loader_thread is not None and self._loader_thread.is_alive():
                return

        def _load() -> None:
            try:
                self.get()
            except Exception:
                logging.exception("failed to preload MOSS-TTS Local v1.5 streaming runtime")

        self._loader_thread = threading.Thread(target=_load, name="moss-tts-local-v1.5-runtime-loader", daemon=True)
        self._loader_thread.start()

    def get(self) -> StreamingRuntime:
        with self._lock:
            if self._runtime is None:
                self._set_status(state="loading")
                try:
                    self._runtime = load_runtime(
                        model_dir=self.model_dir,
                        codec_dir=self.codec_dir,
                        device=self.device,
                        tts_device=self.tts_device,
                        codec_device=self.codec_device,
                        dtype=self.dtype,
                        attn_implementation=self.attn_implementation,
                        codec_weight_dtype=self.codec_weight_dtype,
                        codec_compute_dtype=self.codec_compute_dtype,
                        warmup=self.warmup,
                    )
                except Exception as exc:
                    self._set_status(state="error", error=str(exc))
                    raise
                self._set_status(state="ready")
            return self._runtime


class StreamingJob:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.audio_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=64)
        self.status_lock = threading.Lock()
        self.status: dict[str, Any] = {
            "job_id": job_id,
            "state": "queued",
            "created_at": time.time(),
            "started_at": None,
            "first_audio_at": None,
            "sample_rate": 48000,
            "channels": 2,
            "generated_frames": 0,
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "generated_audio_seconds": 0.0,
            "emitted_audio_seconds": 0.0,
            "lead_seconds": 0.0,
            "error": None,
            "closed": False,
        }
        self.result: dict[str, Any] | None = None
        self.thread: threading.Thread | None = None
        self.is_closed = False

    def update(self, **kwargs: Any) -> None:
        with self.status_lock:
            self.status.update(kwargs)

    def snapshot(self) -> dict[str, Any]:
        with self.status_lock:
            return dict(self.status)


class StreamingJobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, StreamingJob] = {}
        self._lock = threading.Lock()

    def create(self) -> StreamingJob:
        job = StreamingJob(uuid.uuid4().hex)
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> StreamingJob:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"stream job not found: {job_id}")
        return job

    def close(self, job_id: str) -> StreamingJob:
        job = self.get(job_id)
        with job.status_lock:
            job.is_closed = True
            job.status["closed"] = True
            if job.status.get("state") not in {"finished", "error"}:
                job.status["state"] = "closed"
            try:
                job.audio_queue.put_nowait(None)
            except queue.Full:
                pass
        return job


def create_app(
    *,
    model_dir: str,
    codec_dir: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    upload_dir: str | Path = DEFAULT_UPLOAD_DIR,
    device: str = "cuda",
    tts_device: str = "cuda:0",
    codec_device: str = "cuda:0",
    dtype: str = "bfloat16",
    attn_implementation: str = "flash_attention_2",
    codec_weight_dtype: str = "fp32",
    codec_compute_dtype: str = "bf16",
    warmup: bool = True,
    preload: bool = True,
) -> FastAPI:
    runtime_manager = RuntimeManager(
        model_dir=str(model_dir),
        codec_dir=str(codec_dir),
        device=device,
        tts_device=tts_device,
        codec_device=codec_device,
        dtype=dtype,
        attn_implementation=attn_implementation,
        codec_weight_dtype=codec_weight_dtype,
        codec_compute_dtype=codec_compute_dtype,
        warmup=warmup,
    )
    jobs = StreamingJobManager()
    output_dir = Path(output_dir)
    upload_dir = Path(upload_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if preload:
            runtime_manager.get()
        yield

    app = FastAPI(title="MOSS-TTS Local v1.5 Realtime Streaming", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        defaults = {
            "text": "欢迎关注模思智能、上海创智学院与复旦大学自然语言处理实验室。",
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "seed": 1234,
        }
        return HTMLResponse(
            _html(
                defaults=defaults,
                examples=EXAMPLE_ROWS,
                languages=LANGUAGE_TAG_CHOICES,
                runtime=runtime_manager.status(),
            )
        )

    def _put_stream_audio(job: StreamingJob, pcm_bytes: bytes) -> None:
        while True:
            with job.status_lock:
                if job.is_closed:
                    return
            try:
                job.audio_queue.put(pcm_bytes, timeout=0.1)
                return
            except queue.Full:
                continue

    def _run_job(job: StreamingJob, request: StreamingRequest, mode_name: str, streaming_generation: bool) -> None:
        try:
            job.update(
                state="loading_runtime",
                started_at=time.time(),
                max_new_tokens=int(request.max_new_frames),
                mode=mode_name,
                streaming_generation=streaming_generation,
            )
            runtime = runtime_manager.get()
            job.update(state="running", sample_rate=runtime.sample_rate, channels=2, n_vq=runtime.n_vq)
            for event in synthesize_stream(runtime, request, output_dir=output_dir):
                with job.status_lock:
                    if job.is_closed:
                        break
                if event.type == "metadata":
                    job.update(**event.data)
                elif event.type == "progress":
                    job.update(**event.data)
                elif event.type == "audio":
                    waveform = event.data["waveform"]
                    channels = 1 if waveform.ndim == 1 else int(min(2, waveform.shape[0]))
                    with job.status_lock:
                        if job.status.get("first_audio_at") is None:
                            job.status["first_audio_at"] = time.time()
                    if streaming_generation:
                        _put_stream_audio(job, _pcm16le_bytes(waveform))
                    job.update(
                        generated_frames=event.data.get("generated_frames", job.snapshot().get("generated_frames", 0)),
                        emitted_audio_seconds=event.data.get("emitted_audio_seconds", 0.0),
                        generated_audio_seconds=event.data.get("generated_audio_seconds", 0.0),
                        sample_rate=event.data.get("sample_rate", runtime.sample_rate),
                        channels=channels,
                        lead_seconds=event.data.get("lead_seconds", 0.0),
                        generation_lead_seconds=event.data.get("generation_lead_seconds", 0.0),
                        playback_lead_seconds=event.data.get("playback_lead_seconds"),
                        generation_realtime_factor=event.data.get("generation_realtime_factor", 0.0),
                        post_first_generation_realtime_factor=event.data.get(
                            "post_first_generation_realtime_factor"
                        ),
                        first_audio_latency_seconds=event.data.get("first_audio_latency_seconds"),
                        decode_chunks_submitted=event.data.get("decode_chunks_submitted", 0),
                        decode_queue_depth=event.data.get("decode_queue_depth", 0),
                        pending_decode_frames=event.data.get("pending_decode_frames", 0),
                        chunk_frames=event.data.get("chunk_frames", 0),
                    )
                elif event.type == "result":
                    metadata = dict(event.data["metadata"])
                    job.result = {
                        "audio_path": event.data["audio_path"],
                        "tokens_path": event.data["tokens_path"],
                        "metadata_path": event.data["metadata_path"],
                        "metadata": metadata,
                    }
                    job.update(
                        state="finished",
                        generated_frames=metadata.get("generated_frames", 0),
                        emitted_audio_seconds=metadata.get("duration_seconds", 0.0),
                        audio_path=event.data["audio_path"],
                    )
            try:
                job.audio_queue.put_nowait(None)
            except queue.Full:
                pass
        except Exception as exc:  # noqa: BLE001
            job.update(state="error", error=str(exc))
            try:
                job.audio_queue.put_nowait(None)
            except queue.Full:
                pass

    @app.post("/api/generate-stream/start")
    async def generate_stream_start(
        mode: str = Form("voice_clone"),
        language: str = Form(""),
        text: str = Form(...),
        prompt_text: str = Form(""),
        max_new_tokens: int = Form(DEFAULT_MAX_NEW_TOKENS),
        codec_chunk_frames: int = Form(8),
        seed: int = Form(1234),
        tokens_control: int = Form(0),
        tokens: int = Form(0),
        temperature: float = Form(1.7),
        top_p: float = Form(0.8),
        top_k: int = Form(25),
        repetition_penalty: float = Form(1.0),
        streaming_generation: int = Form(1),
        example_audio_path: str = Form(""),
        prompt_audio: UploadFile | None = File(None),
    ) -> JSONResponse:
        text = (text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="text must not be empty")

        mode = (mode or "").strip().lower()
        if mode not in {"voice_clone", "continuation", "continuation_clone"}:
            mode = "voice_clone"
        mode_name = {
            "voice_clone": MODE_CLONE,
            "continuation": MODE_CONTINUE,
            "continuation_clone": MODE_CONTINUE_CLONE,
        }[mode]

        prompt_audio_path = ""
        if prompt_audio is not None and prompt_audio.filename:
            suffix = Path(prompt_audio.filename).suffix or ".wav"
            prompt_path = upload_dir / f"{uuid.uuid4().hex}{suffix}"
            prompt_path.write_bytes(await prompt_audio.read())
            prompt_audio_path = str(prompt_path)
        elif example_audio_path:
            candidate = Path(_decode_reference_path(example_audio_path))
            if candidate.exists() and REFERENCE_AUDIO_DIR in candidate.resolve().parents:
                prompt_audio_path = str(candidate)

        if not prompt_audio_path:
            mode_name = "Direct Generation"

        if mode in {"continuation", "continuation_clone"} and prompt_audio_path:
            if not text:
                raise HTTPException(status_code=400, detail="continuation mode requires text")
            if not (prompt_text or "").strip():
                raise HTTPException(
                    status_code=400,
                    detail="continuation mode requires reference audio transcript",
                )

        max_new_tokens = _safe_int(
            max_new_tokens,
            default=DEFAULT_MAX_NEW_TOKENS,
            minimum=1,
            maximum=DEFAULT_MAX_NEW_TOKENS,
        )
        codec_chunk_frames = _safe_int(codec_chunk_frames, default=8, minimum=0, maximum=32)
        streaming_generation_enabled = bool(_safe_int(streaming_generation, default=1, minimum=0, maximum=1))
        request = StreamingRequest(
            text=text,
            mode="continuation" if not prompt_audio_path or mode in {"continuation", "continuation_clone"} else "voice_clone",
            prompt_text=prompt_text or "",
            prompt_audio_path=prompt_audio_path or None,
            language=_normalize_language(language),
            tokens_control=bool(int(tokens_control)),
            tokens=_safe_int(tokens, default=0, minimum=0),
            max_new_frames=max_new_tokens,
            do_sample=True,
            temperature=_safe_float(temperature, default=1.7, minimum=0.1, maximum=3.0),
            top_p=_safe_float(top_p, default=0.8, minimum=0.1, maximum=1.0),
            top_k=_safe_int(top_k, default=25, minimum=1, maximum=200),
            repetition_penalty=_safe_float(repetition_penalty, default=1.0, minimum=0.8, maximum=2.0),
            seed=None if int(seed) < 0 else int(seed),
            codec_chunk_frames=codec_chunk_frames,
        )
        job = jobs.create()
        thread = threading.Thread(target=_run_job, args=(job, request, mode_name, streaming_generation_enabled), daemon=True)
        job.thread = thread
        thread.start()
        return JSONResponse(
            {
                "job_id": job.job_id,
                "audio_url": f"/api/generate-stream/{job.job_id}/audio",
                "status_url": f"/api/generate-stream/{job.job_id}/status",
                "result_url": f"/api/generate-stream/{job.job_id}/result",
                "sample_rate": runtime_manager.status().get("sample_rate") or 48000,
                "channels": 2,
            }
        )

    @app.get("/api/reference-audio")
    async def reference_audio(path: str) -> FileResponse:
        try:
            reference_root = REFERENCE_AUDIO_DIR.resolve(strict=True)
            candidate = Path(_decode_reference_path(path)).resolve(strict=True)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="reference audio not found") from exc
        if candidate != reference_root and reference_root not in candidate.parents:
            raise HTTPException(status_code=403, detail="reference audio path is not allowed")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="reference audio not found")
        media_type = mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
        return FileResponse(str(candidate), media_type=media_type, filename=candidate.name)

    @app.get("/api/generate-stream/{job_id}/audio")
    async def generate_stream_audio(job_id: str) -> StreamingResponse:
        job = jobs.get(job_id)

        def iterator():
            while True:
                item = job.audio_queue.get()
                if item is None:
                    break
                yield item

        snapshot = job.snapshot()
        return StreamingResponse(
            iterator(),
            media_type="application/octet-stream",
            headers={
                "X-Audio-Codec": "pcm_s16le",
                "X-Audio-Sample-Rate": str(snapshot.get("sample_rate", 48000)),
                "X-Audio-Channels": str(snapshot.get("channels", 2)),
                "X-Stream-Id": job_id,
            },
        )

    @app.get("/api/generate-stream/{job_id}/status")
    async def generate_stream_status(job_id: str) -> JSONResponse:
        return JSONResponse(jobs.get(job_id).snapshot())

    @app.get("/api/generate-stream/{job_id}/result")
    async def generate_stream_result(job_id: str) -> JSONResponse:
        job = jobs.get(job_id)
        if job.result is None:
            raise HTTPException(status_code=404, detail="result is not ready")
        return JSONResponse(job.result)

    @app.get("/api/generate-stream/{job_id}/result-audio")
    async def generate_stream_result_audio(job_id: str) -> FileResponse:
        job = jobs.get(job_id)
        if job.result is None:
            raise HTTPException(status_code=404, detail="result is not ready")
        return FileResponse(job.result["audio_path"], media_type="audio/wav", filename="generated.wav")

    @app.post("/api/generate-stream/{job_id}/close")
    async def generate_stream_close(job_id: str) -> JSONResponse:
        jobs.close(job_id)
        return JSONResponse({"ok": True})

    @app.get("/api/runtime")
    async def runtime_info() -> JSONResponse:
        return JSONResponse(
            {
                "model_dir": str(model_dir),
                "codec_dir": str(codec_dir),
                "output_dir": str(output_dir),
                "upload_dir": str(upload_dir),
                "device": device,
                "tts_device": tts_device,
                "codec_device": codec_device,
                "dtype": dtype,
                "attn_implementation": attn_implementation,
                "codec_weight_dtype": codec_weight_dtype,
                "codec_compute_dtype": codec_compute_dtype,
                "runtime": runtime_manager.status(),
            }
        )

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse(runtime_manager.status())

    return app


def _html(*, defaults: dict[str, Any], examples: list[dict[str, str]], languages: list[str], runtime: dict[str, Any]) -> str:
    replacements = {
        "__DEFAULT_TEXT__": json.dumps(defaults["text"], ensure_ascii=False),
        "__DEFAULT_MAX_NEW_TOKENS__": str(defaults["max_new_tokens"]),
        "__DEFAULT_SEED__": str(defaults["seed"]),
        "__EXAMPLES_JSON__": json.dumps(examples, ensure_ascii=False),
        "__LANGUAGES_JSON__": json.dumps(languages, ensure_ascii=False),
        "__RUNTIME_JSON__": json.dumps(runtime, ensure_ascii=False),
    }
    html = INDEX_HTML
    for key, value in replacements.items():
        html = html.replace(key, value)
    return html


INDEX_HTML = r"""
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MOSS-TTS Studio</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --bg: #0d0f14;
      --surface: #161a22;
      --surface2: #1e2330;
      --surface3: #252c3b;
      --border: #2a3145;
      --border2: #323d55;
      --text: #e8ecf4;
      --muted: #7a8499;
      --accent: #6c63ff;
      --accent-dim: #4d47c3;
      --accent-glow: rgba(108,99,255,0.18);
      --green: #22c55e;
      --green-dim: #16a34a;
      --red: #ef4444;
      --orange: #f97316;
      --yellow: #eab308;
      --radius: 10px;
      --radius-sm: 6px;
    }

    body {
      background: var(--bg);
      color: var(--text);
      font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      min-height: 100vh;
    }

    /* ─── Header ─── */
    .header {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 0 28px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      height: 58px;
    }
    .header-brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .header-logo {
      width: 32px; height: 32px;
      background: linear-gradient(135deg, var(--accent), #a78bfa);
      border-radius: 8px;
      display: flex; align-items: center; justify-content: center;
      font-size: 16px;
    }
    .header-title { font-size: 15px; font-weight: 700; letter-spacing: 0.3px; }
    .header-sub { font-size: 11px; color: var(--muted); margin-top: 1px; }
    .runtime-badge {
      display: flex; align-items: center; gap: 7px;
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 5px 12px;
      font-size: 12px;
      color: var(--muted);
    }
    .runtime-dot {
      width: 8px; height: 8px; border-radius: 50%;
      background: var(--muted);
      flex-shrink: 0;
    }
    .runtime-dot.ready { background: var(--green); box-shadow: 0 0 6px var(--green); }
    .runtime-dot.loading { background: var(--yellow); animation: pulse 1s ease-in-out infinite; }
    .runtime-dot.error { background: var(--red); }

    @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
    @keyframes spin { to{transform:rotate(360deg)} }
    @keyframes fadeIn { from{opacity:0;transform:translateY(6px)} to{opacity:1;transform:none} }

    /* ─── Tabs ─── */
    .tabs-bar {
      display: flex;
      gap: 2px;
      padding: 20px 28px 0;
    }
    .tab-btn {
      display: flex; align-items: center; gap: 8px;
      padding: 10px 22px;
      border-radius: var(--radius) var(--radius) 0 0;
      background: var(--surface2);
      border: 1px solid var(--border);
      border-bottom: none;
      color: var(--muted);
      font-size: 14px; font-weight: 600;
      cursor: pointer;
      transition: background .15s, color .15s;
    }
    .tab-btn.active {
      background: var(--surface);
      color: var(--text);
      border-color: var(--border);
    }
    .tab-btn svg { width:16px; height:16px; }

    /* ─── Main ─── */
    .main {
      padding: 0 28px 40px;
    }
    .tab-panel {
      display: none;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0 var(--radius) var(--radius) var(--radius);
      padding: 28px;
      animation: fadeIn .18s ease;
    }
    .tab-panel.active { display: block; }

    /* ─── Two-col layout ─── */
    .two-col {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
      align-items: start;
    }
    .three-col {
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 900px) {
      .two-col, .three-col { grid-template-columns: 1fr; }
      .tabs-bar, .main { padding-left: 14px; padding-right: 14px; }
    }

    /* ─── Section ─── */
    .section { margin-bottom: 22px; }
    .section-label {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: var(--muted);
      margin-bottom: 10px;
    }

    /* ─── Inputs ─── */
    label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 6px; }
    input[type="text"], input[type="number"], textarea, select {
      width: 100%;
      background: var(--surface2);
      border: 1px solid var(--border2);
      border-radius: var(--radius-sm);
      color: var(--text);
      font: inherit;
      padding: 9px 12px;
      outline: none;
      transition: border-color .15s, box-shadow .15s;
    }
    input[type="text"]:focus, input[type="number"]:focus, textarea:focus, select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-glow);
    }
    textarea { resize: vertical; min-height: 120px; }
    select option { background: var(--surface2); }

    /* ─── Sliders ─── */
    .slider-row {
      display: grid;
      grid-template-columns: 1fr 80px;
      gap: 10px;
      align-items: center;
      margin-bottom: 14px;
    }
    .slider-label { font-size: 12px; color: var(--muted); margin-bottom: 4px; display: flex; justify-content: space-between; }
    .slider-label code { color: var(--text); font-size: 11px; background: var(--surface3); padding: 1px 5px; border-radius: 3px; }
    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
      height: 4px;
      cursor: pointer;
    }
    .range-minmax { display: flex; justify-content: space-between; color: #4a5568; font-size: 10px; margin-top: 2px; }

    /* ─── Buttons ─── */
    button {
      border: none; cursor: pointer; font: inherit; font-weight: 600;
      border-radius: var(--radius-sm);
      padding: 10px 18px;
      transition: filter .15s, transform .08s;
    }
    button:active { transform: scale(0.97); }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-primary { background: var(--accent); color: #fff; }
    .btn-primary:hover:not(:disabled) { filter: brightness(1.15); }
    .btn-success { background: var(--green); color: #fff; }
    .btn-success:hover:not(:disabled) { filter: brightness(1.1); }
    .btn-danger { background: var(--red); color: #fff; }
    .btn-ghost { background: var(--surface3); color: var(--text); border: 1px solid var(--border2); }
    .btn-ghost:hover:not(:disabled) { background: var(--border); }
    .btn-sm { padding: 6px 12px; font-size: 12px; }
    .btn-lg { padding: 13px 24px; font-size: 15px; width: 100%; }

    /* ─── Drop zone ─── */
    .drop-zone {
      border: 2px dashed var(--border2);
      border-radius: var(--radius);
      background: var(--surface2);
      min-height: 140px;
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      gap: 8px;
      color: var(--muted);
      position: relative; overflow: hidden;
      cursor: pointer;
      transition: border-color .15s, background .15s;
    }
    .drop-zone:hover, .drop-zone.drag-over {
      border-color: var(--accent);
      background: rgba(108,99,255,0.06);
    }
    .drop-zone input[type="file"] {
      position: absolute; inset: 0; opacity: 0; cursor: pointer; z-index: 2;
      width: 100%; height: 100%;
    }
    .drop-zone .dz-icon { font-size: 32px; }
    .drop-zone .dz-text { font-size: 13px; }
    .drop-zone .dz-sub { font-size: 11px; color: #4a5568; }
    .drop-zone.has-file { border-color: var(--green); background: rgba(34,197,94,0.06); }
    .drop-zone audio { width: 100%; margin-top: 4px; }

    /* ─── Record bar ─── */
    .record-bar {
      display: flex; align-items: center; gap: 10px;
      padding: 10px 14px;
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      margin-top: 10px;
    }
    .rec-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--muted); flex-shrink: 0; }
    .rec-dot.recording { background: var(--red); animation: pulse 0.8s ease-in-out infinite; }
    .rec-label { font-size: 12px; color: var(--muted); }

    /* ─── Source toggle ─── */
    .source-toggle {
      display: inline-flex;
      border: 1px solid var(--border2);
      border-radius: var(--radius-sm);
      overflow: hidden;
      margin-bottom: 12px;
    }
    .source-btn {
      padding: 6px 14px;
      background: transparent;
      color: var(--muted);
      font-size: 12px; font-weight: 600;
      border: none;
      cursor: pointer;
      transition: background .15s, color .15s;
    }
    .source-btn.active { background: var(--accent); color: #fff; }

    /* ─── Voice card list ─── */
    .voice-list { display: flex; flex-direction: column; gap: 10px; }
    .voice-card {
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
      display: flex; align-items: center; gap: 14px;
      cursor: pointer;
      transition: border-color .15s, box-shadow .15s;
      animation: fadeIn .18s ease;
    }
    .voice-card:hover { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-glow); }
    .voice-card.selected { border-color: var(--accent); background: rgba(108,99,255,0.08); }
    .voice-avatar {
      width: 42px; height: 42px; border-radius: 50%;
      background: linear-gradient(135deg, var(--accent), #a78bfa);
      display: flex; align-items: center; justify-content: center;
      font-size: 18px; flex-shrink: 0;
    }
    .voice-info { flex: 1; min-width: 0; }
    .voice-name { font-weight: 700; font-size: 14px; }
    .voice-meta { font-size: 11px; color: var(--muted); margin-top: 2px; }
    .voice-actions { display: flex; gap: 6px; }

    /* ─── Params summary badge ─── */
    .params-badge {
      display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px;
    }
    .param-chip {
      font-size: 10px;
      background: var(--surface3);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 2px 6px;
      color: var(--muted);
    }
    .param-chip span { color: var(--text); }

    /* ─── Progress ─── */
    .progress-bar {
      height: 5px;
      background: var(--surface3);
      border-radius: 99px;
      overflow: hidden;
      margin: 10px 0;
    }
    .progress-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), #a78bfa);
      border-radius: 99px;
      transition: width .2s ease;
    }

    /* ─── Status box ─── */
    .status-box {
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 12px;
      font: 11px/1.6 ui-monospace, "SF Mono", Menlo, Consolas, monospace;
      color: var(--muted);
      max-height: 200px;
      overflow-y: auto;
      white-space: pre-wrap;
    }

    /* ─── Audio output ─── */
    audio { width: 100%; accent-color: var(--accent); }
    audio:disabled { opacity: 0.45; }
    .audio-wrapper {
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px;
    }

    /* ─── Accordion ─── */
    details.accordion {
      border: 1px solid var(--border);
      border-radius: var(--radius);
      background: var(--surface2);
    }
    details.accordion summary {
      padding: 12px 16px;
      cursor: pointer;
      list-style: none;
      font-size: 13px; font-weight: 600;
      display: flex; align-items: center; justify-content: space-between;
      user-select: none;
    }
    details.accordion summary::-webkit-details-marker { display: none; }
    details.accordion summary::after { content: "▾"; color: var(--muted); }
    details.accordion[open] summary::after { content: "▴"; }
    details.accordion[open] summary { border-bottom: 1px solid var(--border); }
    .accordion-body { padding: 16px; }

    /* ─── Toast ─── */
    #toast {
      position: fixed; bottom: 24px; right: 24px; z-index: 9999;
      background: var(--surface2);
      border: 1px solid var(--border2);
      border-radius: var(--radius);
      padding: 12px 18px;
      font-size: 13px;
      box-shadow: 0 8px 24px rgba(0,0,0,0.5);
      transform: translateY(20px); opacity: 0;
      transition: transform .2s, opacity .2s;
      pointer-events: none;
    }
    #toast.show { transform: translateY(0); opacity: 1; }
    #toast.success { border-left: 3px solid var(--green); }
    #toast.error { border-left: 3px solid var(--red); }

    /* ─── Misc ─── */
    .hint { font-size: 11px; color: var(--muted); margin-top: 4px; }
    .row { display: flex; gap: 10px; align-items: center; }
    .row-end { display: flex; gap: 10px; justify-content: flex-end; align-items: center; }
    hr { border: none; border-top: 1px solid var(--border); margin: 20px 0; }
    .empty-state {
      text-align: center; padding: 40px 20px;
      color: var(--muted); font-size: 13px;
    }
    .empty-state .empty-icon { font-size: 40px; margin-bottom: 10px; }
    .tag {
      font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px;
      padding: 2px 8px; border-radius: 20px;
    }
    .tag-accent { background: rgba(108,99,255,0.15); color: var(--accent); }

    .mode-pills { display: flex; gap: 6px; flex-wrap: wrap; }
    .mode-pill {
      display: inline-flex; align-items: center; gap: 6px;
      border: 1px solid var(--border2);
      border-radius: var(--radius-sm);
      padding: 7px 12px;
      cursor: pointer; font-size: 13px;
      color: var(--muted);
      background: var(--surface2);
      transition: border-color .15s, color .15s, background .15s;
    }
    .mode-pill input[type="radio"] { display: none; }
    .mode-pill.checked { border-color: var(--accent); color: var(--text); background: rgba(108,99,255,0.1); }

    .spinner {
      display: inline-block; width: 14px; height: 14px;
      border: 2px solid rgba(255,255,255,.2);
      border-top-color: #fff;
      border-radius: 50%;
      animation: spin .6s linear infinite;
      vertical-align: middle;
    }

    .divider { display: flex; align-items: center; gap: 10px; color: var(--muted); font-size: 11px; margin: 14px 0; }
    .divider::before, .divider::after { content: ""; flex: 1; border-top: 1px solid var(--border); }
  </style>
</head>
<body>

<!-- ─── HEADER ─── -->
<header class="header">
  <div class="header-brand">
    <div class="header-logo">🎙</div>
    <div>
      <div class="header-title">MOSS-TTS Studio</div>
      <div class="header-sub">v1.5 — Clonación y Síntesis de Voz</div>
    </div>
  </div>
  <div class="runtime-badge">
    <div id="runtime-dot" class="runtime-dot"></div>
    <span id="runtime-text">Verificando runtime...</span>
  </div>
</header>

<!-- ─── TABS ─── -->
<div class="tabs-bar">
  <button class="tab-btn active" data-tab="clone" onclick="switchTab('clone')">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 14a3 3 0 0 0 3-3V6a3 3 0 0 0-6 0v5a3 3 0 0 0 3 3z"/><path d="M19 11a7 7 0 0 1-14 0"/><path d="M12 18v3"/><path d="M8 21h8"/></svg>
    Clonar Voz
  </button>
  <button class="tab-btn" data-tab="synth" onclick="switchTab('synth')">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>
    Sintetizar
  </button>
</div>

<div class="main">

<!-- ═══════════════════════════════════════════
     TAB 1: CLONAR VOZ
═══════════════════════════════════════════ -->
<div id="tab-clone" class="tab-panel active">
  <div class="two-col">

    <!-- LEFT: Audio + Params -->
    <div>
      <div class="section">
        <div class="section-label">1. Nombre del perfil de voz</div>
        <input type="text" id="clone-voice-name" placeholder="Ej: María, Narrador en inglés, Voz grave..." maxlength="64">
      </div>

      <div class="section">
        <div class="section-label">2. Audio de referencia (mínimo 1 minuto recomendado)</div>
        <div class="source-toggle">
          <button class="source-btn active" id="src-upload-btn" onclick="setCloneSource('upload')">Subir archivo</button>
          <button class="source-btn" id="src-record-btn" onclick="setCloneSource('record')">Grabar</button>
        </div>

        <!-- Upload zone -->
        <div id="clone-upload-zone" class="drop-zone" id="drop-zone">
          <input type="file" id="clone-audio-file" accept="audio/*,.wav,.mp3,.flac,.m4a,.ogg,.aac" onchange="onCloneAudioFileChange()">
          <div id="dz-content">
            <div class="dz-icon">🎵</div>
            <div class="dz-text">Arrastra aquí tu audio o haz clic para seleccionar</div>
            <div class="dz-sub">WAV, MP3, FLAC, M4A, AAC · Recomendado: +1 min</div>
          </div>
          <div id="dz-preview" style="display:none; width:100%; padding:12px; flex-direction:column; gap:6px;">
            <audio id="clone-audio-preview" controls></audio>
            <div id="dz-filename" style="font-size:11px; color:var(--muted); text-align:center;"></div>
          </div>
        </div>

        <!-- Record zone -->
        <div id="clone-record-zone" style="display:none;">
          <div class="record-bar">
            <div id="rec-dot" class="rec-dot"></div>
            <div id="rec-status" class="rec-label">Listo para grabar</div>
            <div style="flex:1"></div>
            <button id="rec-toggle-btn" class="btn-ghost btn-sm" onclick="toggleRecording()">Iniciar grabación</button>
          </div>
          <div id="clone-record-preview" style="margin-top:10px; display:none;">
            <audio id="clone-recorded-audio" controls style="width:100%;"></audio>
          </div>
        </div>

        <div class="row-end" style="margin-top:8px;">
          <button class="btn-ghost btn-sm" onclick="clearCloneAudio()">Limpiar audio</button>
        </div>
      </div>

      <div class="section">
        <div class="section-label">3. Modo de clonación</div>
        <div class="mode-pills">
          <label class="mode-pill checked" id="pill-voice-clone">
            <input type="radio" name="clone-mode" value="voice_clone" checked onchange="updateModePills()"> Clonar timbre
          </label>
          <label class="mode-pill" id="pill-continuation">
            <input type="radio" name="clone-mode" value="continuation" onchange="updateModePills()"> Continuación
          </label>
          <label class="mode-pill" id="pill-continuation-clone">
            <input type="radio" name="clone-mode" value="continuation_clone" onchange="updateModePills()"> Continuación + Clonar
          </label>
        </div>
        <div id="transcript-section" class="section" style="margin-top:14px; display:none;">
          <label for="clone-prompt-text">Transcripción del audio de referencia <span style="color:var(--red)">*</span></label>
          <textarea id="clone-prompt-text" placeholder="Escribe aquí el texto exacto que dice el audio de referencia..." style="min-height:80px;"></textarea>
          <div class="hint">Requerido para los modos Continuación. Debe coincidir con el audio subido.</div>
        </div>
      </div>

      <div class="section">
        <div class="section-label">4. Idioma</div>
        <select id="clone-language"></select>
        <div class="hint">Selecciona el idioma del audio de referencia. "Auto" funciona bien para Español, Chino e Inglés.</div>
      </div>
    </div>

    <!-- RIGHT: Parameters -->
    <div>
      <details class="accordion" open>
        <summary>Parámetros de síntesis</summary>
        <div class="accordion-body">
          <div class="slider-row">
            <div>
              <div class="slider-label">temperature <code id="lbl-temperature">1.70</code></div>
              <input type="range" id="temperature-r" min="0.1" max="3" step="0.05" value="1.7" oninput="syncSlider('temperature')">
              <div class="range-minmax"><span>0.1</span><span>3.0</span></div>
            </div>
            <input type="number" id="temperature" min="0.1" max="3" step="0.05" value="1.7" oninput="syncInput('temperature')">
          </div>
          <div class="slider-row">
            <div>
              <div class="slider-label">top_p <code id="lbl-top-p">0.80</code></div>
              <input type="range" id="top-p-r" min="0.1" max="1" step="0.01" value="0.8" oninput="syncSlider('top-p')">
              <div class="range-minmax"><span>0.1</span><span>1.0</span></div>
            </div>
            <input type="number" id="top-p" min="0.1" max="1" step="0.01" value="0.8" oninput="syncInput('top-p')">
          </div>
          <div class="slider-row">
            <div>
              <div class="slider-label">top_k <code id="lbl-top-k">25</code></div>
              <input type="range" id="top-k-r" min="1" max="200" step="1" value="25" oninput="syncSlider('top-k')">
              <div class="range-minmax"><span>1</span><span>200</span></div>
            </div>
            <input type="number" id="top-k" min="1" max="200" step="1" value="25" oninput="syncInput('top-k')">
          </div>
          <div class="slider-row">
            <div>
              <div class="slider-label">repetition_penalty <code id="lbl-rep-pen">1.00</code></div>
              <input type="range" id="rep-pen-r" min="0.8" max="2" step="0.05" value="1.0" oninput="syncSlider('rep-pen')">
              <div class="range-minmax"><span>0.8</span><span>2.0</span></div>
            </div>
            <input type="number" id="rep-pen" min="0.8" max="2" step="0.05" value="1.0" oninput="syncInput('rep-pen')">
          </div>
          <div class="slider-row">
            <div>
              <div class="slider-label">max_new_tokens <code id="lbl-max-tokens">7500</code></div>
              <input type="range" id="max-tokens-r" min="1" max="7500" step="1" value="__DEFAULT_MAX_NEW_TOKENS__" oninput="syncSlider('max-tokens')">
              <div class="range-minmax"><span>1</span><span>7500</span></div>
            </div>
            <input type="number" id="max-tokens" min="1" max="7500" step="1" value="__DEFAULT_MAX_NEW_TOKENS__" oninput="syncInput('max-tokens')">
          </div>
          <div class="slider-row">
            <div>
              <div class="slider-label">codec_chunk_frames <code id="lbl-codec-chunk">8</code></div>
              <input type="range" id="codec-chunk-r" min="0" max="32" step="1" value="8" oninput="syncSlider('codec-chunk')">
              <div class="range-minmax"><span>0 (auto)</span><span>32</span></div>
            </div>
            <input type="number" id="codec-chunk" min="0" max="32" step="1" value="8" oninput="syncInput('codec-chunk')">
          </div>
          <div class="slider-row">
            <div>
              <div class="slider-label">seed <code id="lbl-seed">1234</code></div>
              <input type="range" id="seed-r" min="-1" max="999999" step="1" value="__DEFAULT_SEED__" oninput="syncSlider('seed')">
              <div class="range-minmax"><span>-1 (aleatorio)</span><span>999999</span></div>
            </div>
            <input type="number" id="seed" min="-1" step="1" value="__DEFAULT_SEED__" oninput="syncInput('seed')">
          </div>
          <div class="slider-row">
            <div>
              <div class="slider-label">playback_delay (s) <code id="lbl-pb-delay">0.08</code></div>
              <input type="range" id="pb-delay-r" min="0" max="2" step="0.01" value="0.08" oninput="syncSlider('pb-delay')">
              <div class="range-minmax"><span>0</span><span>2.0</span></div>
            </div>
            <input type="number" id="pb-delay" min="0" max="2" step="0.01" value="0.08" oninput="syncInput('pb-delay')">
          </div>
          <hr>
          <div style="display:flex; flex-direction:column; gap:8px;">
            <label style="display:flex; align-items:center; gap:8px; cursor:pointer; color:var(--text);">
              <input type="checkbox" id="streaming-gen" checked> Streaming en tiempo real
            </label>
          </div>
        </div>
      </details>

      <div style="margin-top:16px; padding:14px; background:var(--surface2); border:1px solid var(--border); border-radius:var(--radius);">
        <div style="font-size:12px; color:var(--muted); margin-bottom:8px;">Equivalente a llamar la función:</div>
        <div id="params-fn-preview" style="font:12px ui-monospace,'SF Mono',Menlo,Consolas,monospace; color:var(--accent); word-break:break-all;"></div>
      </div>

      <div style="margin-top:20px;">
        <button id="save-voice-btn" class="btn-success btn-lg" onclick="saveVoice()">
          Guardar perfil de voz
        </button>
      </div>
    </div>
  </div>

  <hr>

  <!-- Saved voices list (bottom of clone tab) -->
  <div>
    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:14px;">
      <div class="section-label" style="margin-bottom:0">Voces guardadas</div>
      <span id="voices-count" class="tag tag-accent">0 perfiles</span>
    </div>
    <div id="voices-list-clone"></div>
  </div>
</div>


<!-- ═══════════════════════════════════════════
     TAB 2: SINTETIZAR
═══════════════════════════════════════════ -->
<div id="tab-synth" class="tab-panel">
  <div class="two-col">

    <!-- LEFT: Select voice + text -->
    <div>
      <div class="section">
        <div class="section-label">1. Selecciona una voz guardada</div>
        <div id="synth-voice-list">
          <div class="empty-state">
            <div class="empty-icon">🎙</div>
            Todavía no tienes voces guardadas.<br>Ve a la pestaña <b>Clonar Voz</b> para crear un perfil.
          </div>
        </div>
      </div>

      <!-- Selected voice summary -->
      <div id="selected-voice-panel" style="display:none; margin-bottom:20px;">
        <div style="padding:14px; background:rgba(108,99,255,0.08); border:1px solid var(--accent); border-radius:var(--radius);">
          <div style="display:flex; align-items:center; gap:10px; margin-bottom:10px;">
            <div style="font-size:22px">🎙</div>
            <div>
              <div id="svp-name" style="font-weight:700;"></div>
              <div id="svp-meta" style="font-size:11px; color:var(--muted);"></div>
            </div>
          </div>
          <div id="svp-params" class="params-badge"></div>
          <div style="margin-top:10px;">
            <div style="font-size:11px; color:var(--muted); margin-bottom:4px;">Audio de referencia:</div>
            <audio id="svp-audio" controls style="width:100%;"></audio>
          </div>
        </div>
      </div>

      <div class="section">
        <div class="section-label">2. Texto a sintetizar</div>
        <textarea id="synth-text" placeholder="Escribe aquí el texto que quieres que suene con la voz seleccionada..." style="min-height:160px;"></textarea>
        <div class="hint">Puedes usar cualquier idioma que soporte el modelo.</div>
      </div>

      <div class="section">
        <div class="section-label">3. Transcripción (solo modos Continuación)</div>
        <div id="synth-transcript-wrapper" style="display:none;">
          <textarea id="synth-prompt-text" placeholder="Transcripción del audio de referencia..." style="min-height:70px;"></textarea>
          <div class="hint">Requerido si el perfil usa modo Continuación.</div>
        </div>
        <div id="synth-no-transcript" class="hint">No requerido para el modo Clonar timbre.</div>
      </div>

      <div style="display:flex; gap:10px; margin-bottom:20px;">
        <button id="synth-btn" class="btn-primary btn-lg" onclick="startSynth()" style="flex:1;">
          Generar audio
        </button>
        <button id="synth-stop-btn" class="btn-ghost" onclick="stopSynth()" style="min-width:100px;" disabled>
          Detener
        </button>
      </div>
    </div>

    <!-- RIGHT: Output + status -->
    <div>
      <div class="section">
        <div class="section-label">Salida de audio</div>
        <div class="audio-wrapper">
          <audio id="synth-audio-output" controls disabled style="width:100%;"></audio>
          <a id="synth-download" href="#" style="display:none; margin-top:8px; display:none; font-size:13px; color:var(--accent); font-weight:600; text-decoration:none;">
            Descargar WAV generado
          </a>
        </div>
      </div>

      <div class="section">
        <div class="section-label">Estado de generación</div>
        <div id="synth-summary" style="font-size:12px; color:var(--muted); margin-bottom:8px; min-height:18px;"></div>
        <div class="progress-bar"><div id="synth-progress" class="progress-fill"></div></div>
        <div id="synth-status" class="status-box">idle</div>
      </div>
    </div>
  </div>
</div>

</div><!-- /main -->

<!-- ─── TOAST ─── -->
<div id="toast"></div>


<script>
// ══════════════════════════════════════════════════════════
//  CONSTANTS from Python template
// ══════════════════════════════════════════════════════════
const EXAMPLES = __EXAMPLES_JSON__;
const LANGUAGES = __LANGUAGES_JSON__;
const INITIAL_RUNTIME = __RUNTIME_JSON__;
const DEFAULT_MAX_NEW_TOKENS = __DEFAULT_MAX_NEW_TOKENS__;

// ══════════════════════════════════════════════════════════
//  DB — IndexedDB for voice storage
// ══════════════════════════════════════════════════════════
const DB_NAME = "moss-tts-studio";
const DB_VERSION = 1;
const STORE = "voices";

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = e => {
      const db = e.target.result;
      if (!db.objectStoreNames.contains(STORE)) {
        db.createObjectStore(STORE, { keyPath: "id" });
      }
    };
    req.onsuccess = e => resolve(e.target.result);
    req.onerror = e => reject(e.target.error);
  });
}

async function dbGetAll() {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readonly");
    const req = tx.objectStore(STORE).getAll();
    req.onsuccess = e => resolve(e.target.result || []);
    req.onerror = e => reject(e.target.error);
  });
}

async function dbPut(record) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    const req = tx.objectStore(STORE).put(record);
    req.onsuccess = e => resolve(e.target.result);
    req.onerror = e => reject(e.target.error);
  });
}

async function dbDelete(id) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    const req = tx.objectStore(STORE).delete(id);
    req.onsuccess = () => resolve();
    req.onerror = e => reject(e.target.error);
  });
}

// ══════════════════════════════════════════════════════════
//  TAB
// ══════════════════════════════════════════════════════════
function switchTab(name) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
  if (name === "synth") renderSynthVoiceList();
}

// ══════════════════════════════════════════════════════════
//  RUNTIME BADGE
// ══════════════════════════════════════════════════════════
function apiUrl(path) {
  const cleanPath = String(path || "").replace(/^\/+/, "");
  const pagePath = window.location.pathname.endsWith("/") ? window.location.pathname : window.location.pathname + "/";
  return new URL(cleanPath, window.location.origin + pagePath).toString();
}

function renderRuntime(status) {
  const dot = document.getElementById("runtime-dot");
  const txt = document.getElementById("runtime-text");
  const state = status && status.state ? status.state : "unknown";
  dot.className = "runtime-dot " + (state === "ready" ? "ready" : state === "loading" || state === "loading_runtime" ? "loading" : state === "not_loaded" ? "" : "error");
  const sr = status && status.sample_rate ? ` · ${status.sample_rate}Hz` : "";
  const n = status && status.n_vq ? ` · n_vq=${status.n_vq}` : "";
  const elapsed = status && status.load_elapsed_seconds != null ? ` · ${Number(status.load_elapsed_seconds).toFixed(1)}s` : "";
  txt.textContent = `Runtime: ${state}${elapsed}${sr}${n}${status && status.error ? " · " + status.error : ""}`;
}

renderRuntime(INITIAL_RUNTIME);

async function pollRuntime() {
  try {
    const res = await fetch(apiUrl("api/health"));
    renderRuntime(await res.json());
  } catch { renderRuntime(null); }
}
setInterval(pollRuntime, 2000);
pollRuntime();

// ══════════════════════════════════════════════════════════
//  TOAST
// ══════════════════════════════════════════════════════════
let toastTimer;
function showToast(msg, type = "success") {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.className = "show " + type;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.className = ""; }, 3000);
}

// ══════════════════════════════════════════════════════════
//  LANGUAGES
// ══════════════════════════════════════════════════════════
function setupLanguages() {
  const sel = document.getElementById("clone-language");
  sel.innerHTML = "";
  for (const lang of LANGUAGES) {
    const opt = document.createElement("option");
    opt.value = lang === "Auto (omit)" ? "" : lang;
    opt.textContent = lang;
    sel.appendChild(opt);
  }
}
setupLanguages();

// ══════════════════════════════════════════════════════════
//  SLIDERS
// ══════════════════════════════════════════════════════════
const SLIDER_DEFS = {
  "temperature": { int: false },
  "top-p": { int: false },
  "top-k": { int: true },
  "rep-pen": { int: false },
  "max-tokens": { int: true },
  "codec-chunk": { int: true },
  "seed": { int: true },
  "pb-delay": { int: false },
};

function syncSlider(id) {
  const r = document.getElementById(id + "-r");
  const n = document.getElementById(id);
  const lbl = document.getElementById("lbl-" + id);
  if (n) n.value = r.value;
  if (lbl) lbl.textContent = SLIDER_DEFS[id] && SLIDER_DEFS[id].int ? String(Math.round(Number(r.value))) : Number(r.value).toFixed(id === "temperature" || id === "top-p" || id === "rep-pen" || id === "pb-delay" ? 2 : 0);
  updateParamsFnPreview();
}

function syncInput(id) {
  const r = document.getElementById(id + "-r");
  const n = document.getElementById(id);
  const lbl = document.getElementById("lbl-" + id);
  let val = Number(n.value);
  const min = Number(n.min !== "" ? n.min : r ? r.min : 0);
  const max = Number(n.max !== "" ? n.max : r ? r.max : val);
  if (!Number.isFinite(val)) val = min;
  val = Math.max(min, Math.min(max, val));
  if (SLIDER_DEFS[id] && SLIDER_DEFS[id].int) val = Math.round(val);
  n.value = val;
  if (r) r.value = val;
  if (lbl) lbl.textContent = SLIDER_DEFS[id] && SLIDER_DEFS[id].int ? String(Math.round(val)) : val.toFixed(id === "temperature" || id === "top-p" || id === "rep-pen" || id === "pb-delay" ? 2 : 0);
  updateParamsFnPreview();
}

// Init labels
for (const id of Object.keys(SLIDER_DEFS)) syncSlider(id);

// ══════════════════════════════════════════════════════════
//  PARAMS FUNCTION PREVIEW
// ══════════════════════════════════════════════════════════
function getParams() {
  return {
    temperature: Number(document.getElementById("temperature").value),
    top_p: Number(document.getElementById("top-p").value),
    top_k: Math.round(Number(document.getElementById("top-k").value)),
    rep_pen: Number(document.getElementById("rep-pen").value),
    max_tokens: Math.round(Number(document.getElementById("max-tokens").value)),
    codec_chunk: Math.round(Number(document.getElementById("codec-chunk").value)),
    seed: Math.round(Number(document.getElementById("seed").value)),
    pb_delay: Number(document.getElementById("pb-delay").value),
    streaming: document.getElementById("streaming-gen").checked,
    language: document.getElementById("clone-language").value,
    mode: document.querySelector("input[name='clone-mode']:checked")?.value || "voice_clone",
  };
}

function updateParamsFnPreview() {
  const p = getParams();
  document.getElementById("params-fn-preview").textContent =
    `voice_params(temperature=${p.temperature}, top_p=${p.top_p}, top_k=${p.top_k}, rep_penalty=${p.rep_pen}, max_new_tokens=${p.max_tokens})`;
}
updateParamsFnPreview();
document.getElementById("streaming-gen").addEventListener("change", updateParamsFnPreview);
document.getElementById("clone-language").addEventListener("change", updateParamsFnPreview);

// ══════════════════════════════════════════════════════════
//  MODE PILLS
// ══════════════════════════════════════════════════════════
function updateModePills() {
  const val = document.querySelector("input[name='clone-mode']:checked")?.value;
  document.getElementById("pill-voice-clone").classList.toggle("checked", val === "voice_clone");
  document.getElementById("pill-continuation").classList.toggle("checked", val === "continuation");
  document.getElementById("pill-continuation-clone").classList.toggle("checked", val === "continuation_clone");
  const isCont = val === "continuation" || val === "continuation_clone";
  document.getElementById("transcript-section").style.display = isCont ? "block" : "none";
  updateParamsFnPreview();
}

// ══════════════════════════════════════════════════════════
//  CLONE AUDIO: UPLOAD
// ══════════════════════════════════════════════════════════
let cloneAudioFile = null;
let cloneSource = "upload"; // "upload" | "record"

function setCloneSource(src) {
  cloneSource = src;
  document.getElementById("src-upload-btn").classList.toggle("active", src === "upload");
  document.getElementById("src-record-btn").classList.toggle("active", src === "record");
  document.getElementById("clone-upload-zone").style.display = src === "upload" ? "flex" : "none";
  document.getElementById("clone-record-zone").style.display = src === "record" ? "block" : "none";
}

function onCloneAudioFileChange() {
  const file = document.getElementById("clone-audio-file").files[0];
  if (!file) return;
  cloneAudioFile = file;
  recordedFile = null;
  const url = URL.createObjectURL(file);
  document.getElementById("clone-audio-preview").src = url;
  document.getElementById("dz-filename").textContent = file.name + " · " + (file.size / 1024 / 1024).toFixed(2) + " MB";
  document.getElementById("dz-content").style.display = "none";
  document.getElementById("dz-preview").style.display = "flex";
  document.getElementById("clone-upload-zone").classList.add("has-file");
}

function clearCloneAudio() {
  cloneAudioFile = null;
  recordedFile = null;
  document.getElementById("clone-audio-file").value = "";
  document.getElementById("clone-audio-preview").src = "";
  document.getElementById("dz-content").style.display = "flex";
  document.getElementById("dz-preview").style.display = "none";
  document.getElementById("clone-upload-zone").classList.remove("has-file");
  if (recordingActive) stopRecording(true);
  document.getElementById("clone-record-preview").style.display = "none";
  document.getElementById("clone-recorded-audio").src = "";
}

// Drag & drop
const dz = document.getElementById("clone-upload-zone");
dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag-over"); });
dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
dz.addEventListener("drop", e => {
  e.preventDefault();
  dz.classList.remove("drag-over");
  const file = e.dataTransfer?.files[0];
  if (file && file.type.startsWith("audio/")) {
    cloneAudioFile = file;
    const url = URL.createObjectURL(file);
    document.getElementById("clone-audio-preview").src = url;
    document.getElementById("dz-filename").textContent = file.name;
    document.getElementById("dz-content").style.display = "none";
    document.getElementById("dz-preview").style.display = "flex";
    dz.classList.add("has-file");
  }
});

// ══════════════════════════════════════════════════════════
//  CLONE AUDIO: RECORD
// ══════════════════════════════════════════════════════════
let recordingActive = false;
let recordedFile = null;
let recStream = null, recCtx = null, recSrc = null, recProc = null, recChunks = [], recSR = 48000, recStart = 0, recTimer = null;

function writeAscii(v, o, s) { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); }
function encodeWav(samples, sr) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  writeAscii(v, 0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true);
  writeAscii(v, 8, "WAVE"); writeAscii(v, 12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  writeAscii(v, 36, "data"); v.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (const s of samples) { const c = Math.max(-1, Math.min(1, s)); v.setInt16(off, c < 0 ? c * 32768 : c * 32767, true); off += 2; }
  return buf;
}

function fmtTime(s) { s = Math.max(0, Math.floor(s || 0)); return `${Math.floor(s/60)}:${String(s%60).padStart(2,"0")}`; }

async function toggleRecording() {
  if (recordingActive) { stopRecording(false); return; }
  try {
    recChunks = [];
    recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AC = window.AudioContext || window.webkitAudioContext;
    recCtx = new AC();
    recSR = recCtx.sampleRate || 48000;
    recSrc = recCtx.createMediaStreamSource(recStream);
    recProc = recCtx.createScriptProcessor(4096, 1, 1);
    recordingActive = true;
    recStart = Date.now();
    recProc.onaudioprocess = e => { if (!recordingActive) return; recChunks.push(new Float32Array(e.inputBuffer.getChannelData(0))); };
    recSrc.connect(recProc); recProc.connect(recCtx.destination);
    recTimer = setInterval(() => {
      document.getElementById("rec-status").textContent = "Grabando " + fmtTime((Date.now() - recStart) / 1000);
    }, 200);
    document.getElementById("rec-dot").className = "rec-dot recording";
    document.getElementById("rec-toggle-btn").textContent = "Detener grabación";
    document.getElementById("rec-status").textContent = "Grabando 0:00";
  } catch (err) {
    cleanupRec();
    document.getElementById("rec-status").textContent = String(err);
  }
}

function stopRecording(discard) {
  if (!recordingActive) return;
  recordingActive = false;
  const chunks = recChunks; recChunks = [];
  cleanupRec();
  document.getElementById("rec-dot").className = "rec-dot";
  document.getElementById("rec-toggle-btn").textContent = "Iniciar grabación";
  if (discard || !chunks.length) { document.getElementById("rec-status").textContent = "Listo para grabar."; return; }
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const merged = new Float32Array(total);
  let off = 0; for (const c of chunks) { merged.set(c, off); off += c.length; }
  const wavBuf = encodeWav(merged, recSR);
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  recordedFile = new File([wavBuf], `grabacion_${stamp}.wav`, { type: "audio/wav" });
  cloneAudioFile = null;
  const url = URL.createObjectURL(recordedFile);
  document.getElementById("clone-recorded-audio").src = url;
  document.getElementById("clone-record-preview").style.display = "block";
  const dur = fmtTime(total / recSR);
  document.getElementById("rec-status").textContent = `Grabado: ${dur}`;
}

function cleanupRec() {
  clearInterval(recTimer); recTimer = null;
  if (recProc) { try { recProc.disconnect(); } catch {} recProc.onaudioprocess = null; recProc = null; }
  if (recSrc) { try { recSrc.disconnect(); } catch {} recSrc = null; }
  if (recStream) { recStream.getTracks().forEach(t => t.stop()); recStream = null; }
  if (recCtx) { recCtx.close().catch(() => {}); recCtx = null; }
}

// ══════════════════════════════════════════════════════════
//  SAVE VOICE
// ══════════════════════════════════════════════════════════
async function saveVoice() {
  const name = document.getElementById("clone-voice-name").value.trim();
  if (!name) { showToast("Pon un nombre al perfil de voz", "error"); return; }
  const audio = cloneAudioFile || recordedFile;
  if (!audio) { showToast("Sube o graba un audio de referencia", "error"); return; }
  const params = getParams();
  const mode = params.mode;
  const isCont = mode === "continuation" || mode === "continuation_clone";
  const transcript = document.getElementById("clone-prompt-text").value.trim();
  if (isCont && !transcript) { showToast("Falta la transcripción del audio (requerida para Continuación)", "error"); return; }

  const btn = document.getElementById("save-voice-btn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Guardando...';

  try {
    // Read audio as ArrayBuffer for storage
    const arrayBuf = await audio.arrayBuffer();
    const record = {
      id: Date.now().toString(),
      name,
      createdAt: new Date().toISOString(),
      audioName: audio.name,
      audioType: audio.type || "audio/wav",
      audioData: arrayBuf,
      params: {
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k,
        rep_pen: params.rep_pen,
        max_tokens: params.max_tokens,
        codec_chunk: params.codec_chunk,
        seed: params.seed,
        pb_delay: params.pb_delay,
        streaming: params.streaming,
        language: params.language,
        mode: params.mode,
        transcript: isCont ? transcript : "",
      },
    };
    await dbPut(record);
    showToast(`Voz "${name}" guardada correctamente`, "success");
    renderVoiceListClone();
  } catch (err) {
    showToast("Error al guardar: " + err, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Guardar perfil de voz";
  }
}

// ══════════════════════════════════════════════════════════
//  VOICE LISTS
// ══════════════════════════════════════════════════════════
function makeParamsBadge(p) {
  return `
    <div class="params-badge">
      <span class="param-chip">temp <span>${p.temperature}</span></span>
      <span class="param-chip">top_p <span>${p.top_p}</span></span>
      <span class="param-chip">top_k <span>${p.top_k}</span></span>
      <span class="param-chip">rep <span>${p.rep_pen}</span></span>
      <span class="param-chip">tokens <span>${p.max_tokens}</span></span>
      <span class="param-chip">modo <span>${p.mode}</span></span>
      ${p.language ? `<span class="param-chip">lang <span>${p.language}</span></span>` : ""}
    </div>`;
}

async function renderVoiceListClone() {
  const voices = await dbGetAll();
  const cnt = document.getElementById("voices-count");
  const list = document.getElementById("voices-list-clone");
  cnt.textContent = voices.length + " perfiles";
  if (!voices.length) {
    list.innerHTML = '<div class="empty-state"><div class="empty-icon">🎙</div>Aún no has guardado ninguna voz. Completa el formulario arriba y haz clic en <b>Guardar perfil de voz</b>.</div>';
    return;
  }
  list.innerHTML = '<div class="voice-list">' + voices.map(v => `
    <div class="voice-card" id="vc-${v.id}">
      <div class="voice-avatar">🎙</div>
      <div class="voice-info">
        <div class="voice-name">${escHtml(v.name)}</div>
        <div class="voice-meta">${escHtml(v.audioName || "audio")} · ${new Date(v.createdAt).toLocaleString()}</div>
        ${makeParamsBadge(v.params)}
      </div>
      <div class="voice-actions">
        <button class="btn-ghost btn-sm" onclick="deleteVoice('${v.id}')">Eliminar</button>
      </div>
    </div>`).join("") + "</div>";
}

async function deleteVoice(id) {
  if (!confirm("¿Eliminar este perfil de voz? Esta acción no se puede deshacer.")) return;
  await dbDelete(id);
  showToast("Voz eliminada", "success");
  renderVoiceListClone();
  if (selectedVoice && selectedVoice.id === id) {
    selectedVoice = null;
    renderSynthVoiceList();
    updateSelectedVoicePanel();
  }
}

function escHtml(s) { return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }

// ── Synth voice list ──
let selectedVoice = null;

async function renderSynthVoiceList() {
  const voices = await dbGetAll();
  const list = document.getElementById("synth-voice-list");
  if (!voices.length) {
    list.innerHTML = '<div class="empty-state"><div class="empty-icon">🎙</div>Todavía no tienes voces guardadas.<br>Ve a la pestaña <b>Clonar Voz</b> para crear un perfil.</div>';
    selectedVoice = null;
    updateSelectedVoicePanel();
    return;
  }
  list.innerHTML = '<div class="voice-list" style="margin-bottom:16px;">' + voices.map(v => `
    <div class="voice-card${selectedVoice && selectedVoice.id === v.id ? " selected" : ""}" onclick="selectVoice('${v.id}')">
      <div class="voice-avatar">🎙</div>
      <div class="voice-info">
        <div class="voice-name">${escHtml(v.name)}</div>
        <div class="voice-meta">${escHtml(v.audioName || "")} · ${new Date(v.createdAt).toLocaleString()}</div>
        ${makeParamsBadge(v.params)}
      </div>
    </div>`).join("") + "</div>";
}

async function selectVoice(id) {
  const voices = await dbGetAll();
  selectedVoice = voices.find(v => v.id === id) || null;
  await renderSynthVoiceList();
  updateSelectedVoicePanel();
}

function updateSelectedVoicePanel() {
  const panel = document.getElementById("selected-voice-panel");
  const tw = document.getElementById("synth-transcript-wrapper");
  const nt = document.getElementById("synth-no-transcript");
  if (!selectedVoice) { panel.style.display = "none"; return; }
  panel.style.display = "block";
  const v = selectedVoice;
  document.getElementById("svp-name").textContent = v.name;
  document.getElementById("svp-meta").textContent = v.audioName + " · " + new Date(v.createdAt).toLocaleString();
  document.getElementById("svp-params").innerHTML = makeParamsBadge(v.params);
  // Set audio preview
  const blob = new Blob([v.audioData], { type: v.audioType || "audio/wav" });
  const url = URL.createObjectURL(blob);
  const audioEl = document.getElementById("svp-audio");
  audioEl.src = url;
  // Transcript visibility
  const isCont = v.params.mode === "continuation" || v.params.mode === "continuation_clone";
  tw.style.display = isCont ? "block" : "none";
  nt.style.display = isCont ? "none" : "block";
  if (isCont && v.params.transcript) {
    document.getElementById("synth-prompt-text").value = v.params.transcript;
  }
}

// ══════════════════════════════════════════════════════════
//  SYNTHESIS STREAMING (same core logic as original)
// ══════════════════════════════════════════════════════════
let synthJob = null;
let synthAC = null;
let synthNextTime = 0;
let synthStatusTimer = null;
let synthAbort = null;
let synthPaused = false;
let synthPending = [];
let synthPendingSec = 0;
let synthPlaybackStarted = false;
let synthStreamingEnabled = true;
let synthPbDelay = 0.08;
const MIN_BUFFER = 0.32;

function setStatus(obj) {
  const el = document.getElementById("synth-status");
  el.textContent = typeof obj === "string" ? obj : JSON.stringify(obj, null, 2);
  if (obj && typeof obj === "object" && obj.generated_frames != null && obj.max_new_tokens) {
    const pct = Math.min(100, 100 * obj.generated_frames / obj.max_new_tokens);
    document.getElementById("synth-progress").style.width = pct.toFixed(1) + "%";
  }
}

function setSummary(txt) { document.getElementById("synth-summary").textContent = txt; }

function mergeU8(a, b) { const m = new Uint8Array(a.length + b.length); m.set(a); m.set(b, a.length); return m; }

function pcm16ToAudioBuf(bytes, sr, ch) {
  const bpf = ch * 2, frames = Math.floor(bytes.byteLength / bpf);
  const buf = synthAC.createBuffer(ch, frames, sr);
  const view = new DataView(bytes.buffer, bytes.byteOffset, frames * bpf);
  for (let c = 0; c < ch; c++) {
    const data = buf.getChannelData(c);
    for (let f = 0; f < frames; f++) data[f] = view.getInt16((f * ch + c) * 2, true) / 32768;
  }
  return buf;
}

function schedulePcm(bytes, sr, ch) {
  if (!synthAC) {
    const AC = window.AudioContext || window.webkitAudioContext;
    synthAC = new AC({ sampleRate: sr });
    synthNextTime = 0; synthPaused = false;
  }
  const buf = pcm16ToAudioBuf(bytes, sr, ch);
  if (!buf.length) return;
  const src = synthAC.createBufferSource();
  src.buffer = buf; src.connect(synthAC.destination);
  const t = Math.max(synthNextTime || (synthAC.currentTime + synthPbDelay), synthAC.currentTime + 0.02);
  src.start(t); synthNextTime = t + buf.duration;
}

function chunkDur(bytes, sr, ch) { return Math.floor(bytes.byteLength / (Math.max(1, ch) * 2)) / Math.max(1, sr); }

function enqueueRealtime(bytes, sr, ch) {
  if (synthPlaybackStarted) { schedulePcm(bytes, sr, ch); return; }
  synthPending.push({ bytes, sr, ch });
  synthPendingSec += chunkDur(bytes, sr, ch);
  if (synthPendingSec >= MIN_BUFFER) flushPending();
}

function flushPending() {
  const chunks = synthPending; synthPending = []; synthPendingSec = 0; synthPlaybackStarted = true;
  for (const c of chunks) schedulePcm(c.bytes, c.sr, c.ch);
}

function resetBuffer() { synthPending = []; synthPendingSec = 0; synthPlaybackStarted = false; }

async function monitorCompletion() {
  if (!synthAC) return;
  const poll = async () => {
    if (!synthAC) return;
    if (synthPaused || synthNextTime - synthAC.currentTime > 0.05) {
      setTimeout(() => poll().catch(() => {}), 120); return;
    }
    try { await synthAC.close(); } catch {}
    synthAC = null; synthPaused = false; synthNextTime = 0;
  };
  setTimeout(() => poll().catch(() => {}), 120);
}

async function streamAudio(jobId, sr, ch) {
  const res = await fetch(apiUrl(`api/generate-stream/${jobId}/audio`), {
    signal: synthAbort ? synthAbort.signal : undefined,
  });
  if (!res.ok) throw new Error(await res.text());
  const reader = res.body.getReader();
  const resolvedCh = Number(ch || res.headers.get("X-Audio-Channels") || 2);
  const resolvedSR = Number(sr || res.headers.get("X-Audio-Sample-Rate") || 48000);
  const bpf = resolvedCh * 2;
  let rem = new Uint8Array(0);
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      const merged = mergeU8(rem, value);
      const aligned = Math.floor(merged.length / bpf) * bpf;
      if (aligned <= 0) { rem = merged; continue; }
      enqueueRealtime(merged.subarray(0, aligned), resolvedSR, resolvedCh);
      rem = merged.subarray(aligned);
    }
  }
  flushPending();
  monitorCompletion();
}

async function pollSynthStatus(jobId) {
  const status = await fetch(apiUrl(`api/generate-stream/${jobId}/status`)).then(r => r.json());
  setStatus(status);
  setSummary(`Estado: ${status.state} · frames: ${status.generated_frames || 0} · duración: ${Number(status.emitted_audio_seconds || 0).toFixed(2)}s · lead: ${Number(status.lead_seconds || 0).toFixed(2)}s`);
  if (status.state === "finished") {
    clearInterval(synthStatusTimer); synthStatusTimer = null;
    const result = await fetch(apiUrl(`api/generate-stream/${jobId}/result`)).then(r => r.json());
    const dl = document.getElementById("synth-download");
    dl.href = apiUrl(`api/generate-stream/${jobId}/result-audio`);
    dl.style.display = "inline";
    const out = document.getElementById("synth-audio-output");
    out.src = apiUrl(`api/generate-stream/${jobId}/result-audio`);
    out.removeAttribute("disabled"); out.load();
    if (!synthStreamingEnabled) out.play().catch(() => {});
    setSynthActive(false);
    setStatus({ ...status, result });
  }
  if (status.state === "error" || status.state === "closed") {
    clearInterval(synthStatusTimer); synthStatusTimer = null;
    setSynthActive(false);
  }
}

function setSynthActive(active) {
  document.getElementById("synth-btn").disabled = active;
  document.getElementById("synth-stop-btn").disabled = !active;
  if (active) {
    document.getElementById("synth-btn").innerHTML = '<span class="spinner"></span> Generando...';
  } else {
    document.getElementById("synth-btn").textContent = "Generar audio";
  }
}

async function stopSynth() {
  clearInterval(synthStatusTimer); synthStatusTimer = null;
  if (synthAbort) { synthAbort.abort(); synthAbort = null; }
  if (synthJob) {
    fetch(apiUrl(`api/generate-stream/${synthJob}/close`), { method: "POST" }).catch(() => {});
    synthJob = null;
  }
  if (synthAC) { try { await synthAC.close(); } catch {} synthAC = null; }
  synthPaused = false; synthNextTime = 0; resetBuffer();
  setSynthActive(false);
  setStatus("Detenido");
}

async function startSynth() {
  if (!selectedVoice) { showToast("Selecciona una voz primero", "error"); return; }
  const text = document.getElementById("synth-text").value.trim();
  if (!text) { showToast("Escribe el texto que quieres sintetizar", "error"); return; }
  const v = selectedVoice;
  const p = v.params;
  const isCont = p.mode === "continuation" || p.mode === "continuation_clone";
  const promptText = document.getElementById("synth-prompt-text").value.trim();
  if (isCont && !promptText) { showToast("Falta la transcripción del audio de referencia", "error"); return; }

  await stopSynth();
  setSynthActive(true);
  document.getElementById("synth-download").style.display = "none";
  document.getElementById("synth-progress").style.width = "0%";
  document.getElementById("synth-summary").textContent = "";
  const out = document.getElementById("synth-audio-output");
  out.pause(); out.setAttribute("disabled", ""); out.removeAttribute("src"); out.load();

  const form = new FormData();
  form.append("mode", p.mode);
  form.append("language", p.language || "");
  form.append("text", text);
  form.append("prompt_text", isCont ? (promptText || p.transcript || "") : "");
  form.append("max_new_tokens", String(p.max_tokens));
  form.append("codec_chunk_frames", String(p.codec_chunk));
  form.append("seed", String(p.seed));
  form.append("tokens_control", "0");
  form.append("tokens", "0");
  form.append("temperature", String(p.temperature));
  form.append("top_p", String(p.top_p));
  form.append("top_k", String(p.top_k));
  form.append("repetition_penalty", String(p.rep_pen));
  synthStreamingEnabled = p.streaming !== false;
  form.append("streaming_generation", synthStreamingEnabled ? "1" : "0");
  form.append("example_audio_path", "");

  // Re-create File from stored ArrayBuffer
  const audioBlob = new Blob([v.audioData], { type: v.audioType || "audio/wav" });
  const audioFile = new File([audioBlob], v.audioName || "reference.wav", { type: v.audioType || "audio/wav" });
  form.append("prompt_audio", audioFile);

  try {
    setStatus("Iniciando...");
    const res = await fetch(apiUrl("api/generate-stream/start"), { method: "POST", body: form });
    if (!res.ok) throw new Error(await res.text());
    const start = await res.json();
    synthJob = start.job_id;
    synthPbDelay = p.pb_delay || 0.08;
    if (synthStreamingEnabled) {
      synthAbort = new AbortController();
      const AC = window.AudioContext || window.webkitAudioContext;
      synthAC = new AC({ sampleRate: start.sample_rate || 48000 });
      await synthAC.resume();
      resetBuffer();
      streamAudio(synthJob, start.sample_rate || 48000, start.channels || 2).catch(err => {
        if (!String(err).includes("AbortError")) setStatus(String(err));
      });
    } else {
      synthAbort = null; resetBuffer();
    }
    if (synthStatusTimer) clearInterval(synthStatusTimer);
    synthStatusTimer = setInterval(() => pollSynthStatus(synthJob), 500);
    pollSynthStatus(synthJob);
  } catch (err) {
    setSynthActive(false);
    setStatus(String(err));
  }
}

// ══════════════════════════════════════════════════════════
//  INIT
// ══════════════════════════════════════════════════════════
renderVoiceListClone();
</script>
</body>
</html>
"""


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MOSS-TTS Local v1.5 realtime streaming app.")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7861")))
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", str(DEFAULT_MODEL_DIR)))
    parser.add_argument("--codec-dir", default=os.environ.get("CODEC_DIR", str(DEFAULT_CODEC_DIR)))
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR)))
    parser.add_argument("--upload-dir", default=os.environ.get("UPLOAD_DIR", str(DEFAULT_UPLOAD_DIR)))
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument("--tts-device", default=os.environ.get("TTS_DEVICE", "cuda:0"))
    parser.add_argument("--codec-device", default=os.environ.get("CODEC_DEVICE", os.environ.get("TTS_DEVICE", "cuda:0")))
    parser.add_argument("--dtype", default=os.environ.get("TTS_DTYPE", "bfloat16"))
    parser.add_argument("--attn-implementation", default=os.environ.get("ATTN_IMPLEMENTATION", "flash_attention_2"))
    parser.add_argument(
        "--codec-weight-dtype",
        default=os.environ.get("CODEC_WEIGHT_DTYPE", "fp32"),
        choices=["bf16", "bfloat16", "fp32", "float32"],
        help="Codec encoder/decoder parameter dtype. Defaults to fp32; pass bf16 to reduce memory. The quantizer stays fp32.",
    )
    parser.add_argument(
        "--codec-compute-dtype",
        default=os.environ.get("CODEC_COMPUTE_DTYPE", "bf16"),
        choices=["bf16", "fp32"],
        help="Codec non-quantizer autocast compute dtype.",
    )
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-preload", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    app = create_app(
        model_dir=args.model_dir,
        codec_dir=args.codec_dir,
        output_dir=args.output_dir,
        upload_dir=args.upload_dir,
        device=args.device,
        tts_device=args.tts_device or args.device,
        codec_device=args.codec_device or args.tts_device or args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        codec_weight_dtype=args.codec_weight_dtype,
        codec_compute_dtype=args.codec_compute_dtype,
        warmup=not args.no_warmup,
        preload=not args.no_preload,
    )
    uvicorn.run(app, host=args.host, port=int(args.port))


if __name__ == "__main__":
    main()
