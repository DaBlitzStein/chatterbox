"""
Chatterbox HTTP API — a small speech server, in the spirit of Piper's
HTTP mode: the model is loaded once at startup and reused for every
request, so callers only pay the cold-start cost (30-60s) a single time.

Run it with:

    chatterbox-api --model v3 --device cuda --port 8080

Endpoints:
    GET  /health          -> {"status": "ok", ...}
    GET  /languages       -> {"es": "Spanish", ...}
    POST /v1/generate     -> audio/wav
    POST /v1/convert      -> audio/wav (voice conversion)

Note: the model stays resident in VRAM. Do not run this alongside the
Gradio apps on a single small GPU.
"""

from __future__ import annotations

import argparse
import io
import threading

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .mtl_tts import SUPPORTED_LANGUAGES, ChatterboxMultilingualTTS

# One model, one GPU: serialize generation so concurrent requests queue
# instead of racing for VRAM.
_LOCK = threading.Lock()
_STATE: dict = {"tts": None, "vc": None, "device": "cpu", "t3_model": "v3"}


class GenerateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    language_id: str = "en"
    ref_audio: str | None = Field(
        None, description="Server-side path to the reference clip for voice cloning."
    )
    voice: str | None = Field(
        None, description="Server-side path to conditionals saved with save_voice()."
    )
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    temperature: float = 0.8
    top_p: float = 1.0
    min_p: float = 0.05
    repetition_penalty: float = 1.2
    seed: int | None = None
    retry: int = Field(0, ge=0, le=5, description="Retries when output is mostly silent (issue #531).")


class ConvertRequest(BaseModel):
    source_audio: str = Field(..., description="Server-side path to the speech to re-voice.")
    target_voice: str = Field(..., description="Server-side path to the target voice clip.")


app = FastAPI(title="Chatterbox API", version="1")


def _set_seed(seed: int):
    import random

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def _wav_response(wav: np.ndarray, sr: int) -> Response:
    buf = io.BytesIO()
    sf.write(buf, wav.astype(np.float32), sr, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _STATE["tts"] is not None,
        "device": _STATE["device"],
        "t3_model": _STATE["t3_model"],
    }


@app.get("/languages")
def languages():
    return SUPPORTED_LANGUAGES


@app.post("/v1/generate")
def generate(req: GenerateRequest):
    model = _STATE["tts"]
    if model is None:
        raise HTTPException(503, "Model not loaded")
    if req.language_id.lower() not in SUPPORTED_LANGUAGES:
        raise HTTPException(400, f"Unsupported language_id '{req.language_id}'")
    if req.ref_audio is None and req.voice is None and model.conds is None:
        raise HTTPException(400, "Provide ref_audio or voice, or use a build with a built-in voice")

    with _LOCK:
        if req.seed is not None:
            _set_seed(req.seed)
        if req.voice:
            try:
                model.load_voice(req.voice)
            except FileNotFoundError:
                raise HTTPException(404, f"Voice file not found: {req.voice}")

        kwargs = dict(
            text=req.text,
            language_id=req.language_id,
            exaggeration=req.exaggeration,
            cfg_weight=req.cfg_weight,
            temperature=req.temperature,
            top_p=req.top_p,
            min_p=req.min_p,
            repetition_penalty=req.repetition_penalty,
        )
        if req.ref_audio:
            kwargs["audio_prompt_path"] = req.ref_audio

        def gen_fn():
            return model.generate(**kwargs).squeeze(0).detach().cpu().numpy()

        try:
            if req.retry > 0:
                from .qa import generate_with_retry

                wav, attempts = generate_with_retry(gen_fn, model.sr, max_attempts=req.retry + 1)
                if attempts > 1:
                    print(f"Note: generation needed {attempts} attempts (silence gate).")
            else:
                wav = gen_fn()
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))

    return _wav_response(wav, model.sr)


@app.post("/v1/convert")
def convert(req: ConvertRequest):
    model = _STATE["vc"]
    if model is None:
        raise HTTPException(503, "Voice conversion model not loaded (start with --vc)")

    with _LOCK:
        try:
            wav = model.generate(
                audio=req.source_audio,
                target_voice_path=req.target_voice,
            ).squeeze(0).detach().cpu().numpy()
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))

    return _wav_response(wav, model.sr)


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(
        prog="chatterbox-api",
        description="Serve Chatterbox over HTTP with the model resident in memory.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default=None, help="cuda, cpu or mps (default: auto-detect)")
    parser.add_argument("--model", default="v3", help="Multilingual checkpoint: v2 | v3")
    parser.add_argument("--voice", default=None, help="Preload conditionals saved with save_voice()")
    parser.add_argument("--vc", action="store_true", help="Also load the voice-conversion model")
    args = parser.parse_args()

    import uvicorn

    device = args.device or _auto_device()
    _STATE["device"] = device
    _STATE["t3_model"] = args.model

    print(f"Loading ChatterboxMultilingualTTS (t3_model={args.model}) on {device}...")
    _STATE["tts"] = ChatterboxMultilingualTTS.from_pretrained(
        torch.device(device), t3_model=args.model
    )
    if args.voice:
        _STATE["tts"].load_voice(args.voice)
        print(f"Preloaded voice conditionals from {args.voice}")

    if args.vc:
        from .vc import ChatterboxVC

        print(f"Loading ChatterboxVC on {device}...")
        _STATE["vc"] = ChatterboxVC.from_pretrained(device)

    print(f"Serving on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
