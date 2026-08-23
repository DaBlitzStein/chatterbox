"""
Chatterbox CLI — command-line interface for TTS, Turbo, Multilingual and Voice Conversion.

Usage:
    chatterbox tts --text "Hello world" --ref-audio speaker.wav --output out.wav
    chatterbox turbo --text "Hello world [laugh]" --ref-audio speaker.wav --output out.wav
    chatterbox multilingual --text "Hola, mundo" --lang es --ref-audio voz.mp3 --output out.wav
    chatterbox vc --source-audio input.wav --target-voice speaker.wav --output out.wav
    chatterbox voice save --ref-audio voz.mp3 --output voz.conds
    chatterbox voice load --voice voz.conds --text "Hola" --lang es --output out.wav

Advanced options (beyond the baseline CLI in PR #538):
    --model v2|v3       multilingual checkpoint (default: v3)
    --emotion NAME      pick the reference audio by name from --ref-dir
    --chunk             split long text on sentence boundaries (~300 chars per call)
    --loudness LUFS     normalize output loudness (default: -23, use --no-loudness to disable)
    --retry N           regenerate silently-failed chunks up to N times (issue #531)
    --wer               transcribe the output and report the word error rate
"""
import argparse
import os
import random
import re
import sys

import numpy as np
import torch
import torchaudio as ta

from . import __version__


def _auto_device() -> str:
    """Auto-detect the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _set_seed(seed: int):
    """Set random seed for reproducibility (same pattern as multilingual_app.py)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def _validate_file(path: str, label: str):
    """Check that a file exists before loading the model."""
    if path is not None and not os.path.isfile(path):
        print(f"Error: {label} file not found: {path}", file=sys.stderr)
        sys.exit(1)


def _add_common_args(parser: argparse.ArgumentParser):
    """Add arguments common to all TTS subcommands."""
    parser.add_argument(
        "--text", "-t", type=str, default=None,
        help="Text to synthesize (required, or --text-file).",
    )
    parser.add_argument(
        "--text-file", type=str, default=None,
        help="File with the text to synthesize (one line per paragraph).",
    )
    parser.add_argument(
        "--ref-audio", "-r", type=str, default=None,
        help="Reference audio for voice cloning (uses built-in voice if omitted).",
    )
    parser.add_argument(
        "--ref-dir", type=str, default=None,
        help="Directory of reference clips (emotion library). Use with --emotion.",
    )
    parser.add_argument(
        "--emotion", type=str, default=None,
        help="Name of the emotion clip inside --ref-dir (e.g. 'sensual' -> sensual.mp3).",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="output.wav",
        help="Output audio file (default: output.wav).",
    )
    parser.add_argument(
        "--device", "-d", type=str, default=None,
        help="Device: cuda, cpu or mps (default: auto-detect).",
    )
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducible generation.")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature (default: 0.8).")
    parser.add_argument("--repetition-penalty", type=float, default=1.2,
                        help="Repetition penalty (default: 1.2).")
    parser.add_argument("--exaggeration", type=float, default=0.5,
                        help="Emotion exaggeration, 0.25-2.0 (default: 0.5; >=0.7 dramatic).")
    parser.add_argument("--cfg-weight", type=float, default=0.5,
                        help="CFG weight (default: 0.5; ~0.3 expressive pacing).")
    parser.add_argument("--top-p", type=float, default=1.0,
                        help="Top-p sampling (default: 1.0).")
    parser.add_argument("--min-p", type=float, default=0.05,
                        help="Min-p sampling (default: 0.05).")
    parser.add_argument("--chunk", action="store_true",
                        help="Split long text on sentence boundaries (~300 chars per call).")
    parser.add_argument("--loudness", type=float, default=-23.0,
                        help="Normalize output to this LUFS value (default: -23).")
    parser.add_argument("--no-loudness", action="store_true",
                        help="Disable loudness normalization.")
    parser.add_argument("--retry", type=int, default=0,
                        help="Regenerate chunks that come out mostly silent, up to N times (issue #531).")
    parser.add_argument("--wer", action="store_true",
                        help="Transcribe the output with faster-whisper and report the WER.")


def _resolve_ref_audio(args) -> str | None:
    """--ref-audio wins; otherwise pick the clip by name from --ref-dir."""
    if args.ref_audio:
        return args.ref_audio
    if args.ref_dir and args.emotion:
        base = os.path.join(args.ref_dir, args.emotion)
        for ext in (".mp3", ".wav", ".flac", ".m4a", ".ogg"):
            if os.path.isfile(base + ext):
                return base + ext
        print(f"Error: no clip named {args.emotion}.* in {args.ref_dir}", file=sys.stderr)
        sys.exit(1)
    if args.ref_dir and not args.emotion:
        print("Error: --ref-dir requires --emotion.", file=sys.stderr)
        sys.exit(1)
    return None


def _resolve_text(args) -> str:
    if args.text:
        return args.text
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            return " ".join(line.strip() for line in f if line.strip())
    print("Error: --text or --text-file is required.", file=sys.stderr)
    sys.exit(1)


def _split_sentences(text: str, max_chars: int = 300) -> list[str]:
    """Greedy split on sentence boundaries; each chunk <= max_chars."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], ""
    for part in parts:
        if len(current) + len(part) + 1 > max_chars and current:
            chunks.append(current)
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        chunks.append(current)
    return chunks


def _normalize_loudness(wav: np.ndarray, sr: int, target_lufs: float) -> np.ndarray:
    import pyloudnorm as ln

    meter = ln.Meter(sr)
    loudness = meter.integrated_loudness(wav)
    gain = 10.0 ** ((target_lufs - loudness) / 20.0)
    return np.clip(wav * gain, -1.0, 1.0)


def _generate_checked(model, sr, args, generate_kwargs) -> np.ndarray:
    """Generate one chunk, retrying on mostly-silent output when --retry > 0."""
    if args.retry <= 0:
        wav = model.generate(**generate_kwargs).squeeze(0).detach().cpu().numpy()
        return wav

    from .qa import generate_with_retry

    def gen_fn():
        return model.generate(**generate_kwargs).squeeze(0).detach().cpu().numpy()

    wav, attempts = generate_with_retry(gen_fn, sr, max_attempts=args.retry + 1)
    if attempts > 1:
        print(f"Note: chunk needed {attempts} attempts (silence gate).")
    return wav


def _handle_tts(args):
    from .tts import ChatterboxTTS

    ref = _resolve_ref_audio(args)
    _validate_file(ref, "--ref-audio")
    device = args.device or _auto_device()
    if args.seed is not None:
        _set_seed(args.seed)

    print(f"Loading ChatterboxTTS on {device}...")
    model = ChatterboxTTS.from_pretrained(device)
    wavs = _generate_chunks(model, args, ref)
    wav = np.concatenate(wavs)
    if not args.no_loudness:
        wav = _normalize_loudness(wav, model.sr, args.loudness)
    ta.save(args.output, torch.from_numpy(wav).unsqueeze(0), model.sr)
    _maybe_wer_check(args, wav, model.sr)
    print(f"Saved to {args.output}")


def _handle_turbo(args):
    from .tts_turbo import ChatterboxTurboTTS

    ref = _resolve_ref_audio(args)
    if ref is None:
        print("Error: --ref-audio is required for the Turbo model.", file=sys.stderr)
        sys.exit(1)
    _validate_file(ref, "--ref-audio")
    device = args.device or _auto_device()
    if args.seed is not None:
        _set_seed(args.seed)

    print(f"Loading ChatterboxTurboTTS on {device}...")
    model = ChatterboxTurboTTS.from_pretrained(device)
    # Turbo ignores cfg/exaggeration; generate() warns and proceeds.
    wav = model.generate(
        text=_resolve_text(args),
        audio_prompt_path=ref,
        exaggeration=args.exaggeration,
        cfg_weight=args.cfg_weight,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    ).squeeze(0).detach().cpu().numpy()
    ta.save(args.output, torch.from_numpy(wav).unsqueeze(0), model.sr)
    print(f"Saved to {args.output}")


def _handle_multilingual(args):
    from .mtl_tts import ChatterboxMultilingualTTS

    ref = _resolve_ref_audio(args)
    _validate_file(ref, "--ref-audio")
    device = args.device or _auto_device()
    if args.seed is not None:
        _set_seed(args.seed)

    print(f"Loading ChatterboxMultilingualTTS (t3_model={args.model}) on {device}...")
    model = ChatterboxMultilingualTTS.from_pretrained(device, t3_model=args.model)
    wavs = _generate_chunks(model, args, ref, language_id=args.lang)
    wav = np.concatenate(wavs)
    if not args.no_loudness:
        wav = _normalize_loudness(wav, model.sr, args.loudness)
    ta.save(args.output, torch.from_numpy(wav).unsqueeze(0), model.sr)
    _maybe_wer_check(args, wav, model.sr)
    print(f"Saved to {args.output}")


def _generate_chunks(model, args, ref, language_id: str | None = None) -> list[np.ndarray]:
    """Chunked generation; the first chunk prepares conditionals from `ref`."""
    text = _resolve_text(args)
    chunks = _split_sentences(text) if args.chunk else [text]

    def kwargs(chunk, with_ref: bool):
        kw = dict(
            text=chunk,
            exaggeration=args.exaggeration,
            cfg_weight=args.cfg_weight,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
        )
        if language_id is not None:
            kw["language_id"] = language_id
        if with_ref:
            kw["audio_prompt_path"] = ref
        return kw

    wavs = []
    for i, chunk in enumerate(chunks):
        print(f"Generating chunk {i + 1}/{len(chunks)} ({len(chunk)} chars)...")
        wavs.append(_generate_checked(model, model.sr, args, kwargs(chunk, i == 0)))
    return wavs


def _maybe_wer_check(args, wav, sr):
    if not args.wer:
        return
    from .qa import transcribe_check

    try:
        rate, hyp = transcribe_check(_resolve_text(args), wav, sr)
        print(f"WER: {rate:.2f} (transcription: '{hyp}')")
        if rate > 0.5:
            print("Warning: high WER, the output may be garbled.", file=sys.stderr)
    except ImportError as e:
        print(f"Warning: {e}", file=sys.stderr)


def _handle_vc(args):
    from .vc import ChatterboxVC

    _validate_file(args.source_audio, "--source-audio")
    _validate_file(args.target_voice, "--target-voice")
    device = args.device or _auto_device()
    if args.seed is not None:
        _set_seed(args.seed)

    print(f"Loading ChatterboxVC on {device}...")
    model = ChatterboxVC.from_pretrained(device)
    wav = model.generate(
        audio=args.source_audio,
        target_voice_path=args.target_voice,
    ).squeeze(0).detach().cpu().numpy()
    ta.save(args.output, torch.from_numpy(wav).unsqueeze(0), model.sr)
    print(f"Saved to {args.output}")


def _handle_voice_save(args):
    from .mtl_tts import ChatterboxMultilingualTTS

    _validate_file(args.ref_audio, "--ref-audio")
    device = args.device or _auto_device()

    print(f"Loading ChatterboxMultilingualTTS (t3_model={args.model}) on {device}...")
    model = ChatterboxMultilingualTTS.from_pretrained(device, t3_model=args.model)
    model.prepare_conditionals(args.ref_audio, exaggeration=args.exaggeration)
    model.conds.save(args.output)
    print(f"Voice conditionals saved to {args.output}")


def _handle_voice_load(args):
    from .mtl_tts import ChatterboxMultilingualTTS, Conditionals

    _validate_file(args.voice, "--voice")
    device = args.device or _auto_device()

    print(f"Loading ChatterboxMultilingualTTS (t3_model={args.model}) on {device}...")
    model = ChatterboxMultilingualTTS.from_pretrained(device, t3_model=args.model)
    model.conds = Conditionals.load(args.voice).to(device)
    wavs = _generate_chunks(model, args, None, language_id=args.lang)
    wav = np.concatenate(wavs)
    if not args.no_loudness:
        wav = _normalize_loudness(wav, model.sr, args.loudness)
    ta.save(args.output, torch.from_numpy(wav).unsqueeze(0), model.sr)
    _maybe_wer_check(args, wav, model.sr)
    print(f"Saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(
        prog="chatterbox",
        description="Chatterbox CLI — TTS, Turbo, Multilingual and Voice Conversion.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, handler in (
        ("tts", _handle_tts),
        ("turbo", _handle_turbo),
        ("multilingual", _handle_multilingual),
    ):
        p = sub.add_parser(name, help=handler.__doc__ or name)
        _add_common_args(p)
        if name == "multilingual":
            p.add_argument("--lang", type=str, default="en",
                           help="Language id (default: en).")
            p.add_argument("--model", type=str, default="v3",
                           help="Multilingual checkpoint: v2 | v3 | es-es (default: v3).")

    p = sub.add_parser("vc", help="Convert any speech audio to the target voice.")
    p.add_argument("--source-audio", type=str, required=True,
                   help="Input audio to re-voice.")
    p.add_argument("--target-voice", type=str, required=True,
                   help="Reference audio of the target voice.")
    p.add_argument("--output", "-o", type=str, default="output.wav")
    p.add_argument("--device", "-d", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)

    p = sub.add_parser("voice", help="Save or load voice conditionals.")
    vsub = p.add_subparsers(dest="voice_command", required=True)
    ps = vsub.add_parser("save", help="Prepare conditionals from a reference and save them.")
    ps.add_argument("--ref-audio", "-r", type=str, required=True)
    ps.add_argument("--output", "-o", type=str, default="voice.conds")
    ps.add_argument("--device", "-d", type=str, default=None)
    ps.add_argument("--model", type=str, default="v3")
    ps.add_argument("--exaggeration", type=float, default=0.5)
    pl = vsub.add_parser("load", help="Generate using saved conditionals.")
    pl.add_argument("--voice", type=str, required=True)
    pl.add_argument("--model", type=str, default="v3")
    pl.add_argument("--lang", type=str, default="en")
    _add_common_args(pl)

    args = parser.parse_args()

    if args.command == "tts":
        _handle_tts(args)
    elif args.command == "turbo":
        _handle_turbo(args)
    elif args.command == "multilingual":
        _handle_multilingual(args)
    elif args.command == "vc":
        _handle_vc(args)
    elif args.command == "voice":
        if args.voice_command == "save":
            _handle_voice_save(args)
        elif args.voice_command == "load":
            _handle_voice_load(args)


if __name__ == "__main__":
    main()
