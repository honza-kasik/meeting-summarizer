"""Audio transcription with timestamped speaker diarization.

The portable backend uses faster-whisper on CPU/CUDA. Apple Silicon can use
MLX Whisper so transcription runs through Metal. Speaker diarization is kept
behind one pyannote adapter and can run on CPU, CUDA, or Apple MPS.
"""

import argparse
import json
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Iterable


DEFAULT_WHISPER_MODEL = "medium"
DEFAULT_BACKEND = "faster-whisper"
DEFAULT_DEVICE = "cpu"
DEFAULT_COMPUTE_TYPE = "int8"
DEFAULT_DIARIZATION_DEVICE = "cpu"
DEFAULT_MPS_FALLBACK = "cpu"
MACOS_FFMPEG_REEXEC_MARKER = "MEETING_TRANSCRIBER_FFMPEG_REEXEC"

SAMPLE_RATE = 16000  # Whisper and Silero VAD both work on 16 kHz audio
MAX_SPEECH_GAP = 5.0  # Seconds of silence kept inside one MLX speech clip

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"

WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v2", "large-v3")
MLX_MODEL_IDS = {
    model: f"mlx-community/whisper-{model}-mlx" for model in WHISPER_MODELS
}


@dataclass(frozen=True)
class TranscriptSegment:
    """Backend-neutral transcription segment."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class SpeakerTurn:
    """A time interval assigned to one diarized speaker."""

    start: float
    end: float
    speaker: str


def _format_timestamp(seconds: float) -> str:
    """Convert seconds to the transcript's HH:MM:SS timestamp format."""

    return str(timedelta(seconds=int(seconds)))


def _is_apple_silicon(system: str | None = None, machine: str | None = None) -> bool:
    """Return whether this process is running natively on Apple Silicon."""

    system = system or platform.system()
    machine = machine or platform.machine()
    return system == "Darwin" and machine.lower() in {"arm64", "aarch64"}


def _find_macos_ffmpeg_library_dir() -> Path | None:
    """Find the shared FFmpeg libraries used by Homebrew on macOS."""

    candidates = []
    configured_path = os.environ.get("FFMPEG_LIBRARY_PATH")
    if configured_path:
        candidates.append(Path(configured_path).expanduser())

    ffmpeg_executable = shutil.which("ffmpeg")
    if ffmpeg_executable:
        resolved_executable = Path(ffmpeg_executable).resolve()
        candidates.append(resolved_executable.parent.parent / "lib")

    candidates.extend(
        [
            Path("/opt/homebrew/opt/ffmpeg/lib"),
            Path("/opt/homebrew/lib"),
            Path("/usr/local/opt/ffmpeg/lib"),
            Path("/usr/local/lib"),
        ]
    )

    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("libavutil.*.dylib")):
            return candidate.resolve()
    return None


def _ensure_macos_ffmpeg_library_path() -> None:
    """Relaunch once so TorchCodec can resolve Homebrew FFmpeg libraries.

    macOS reads dynamic-loader search paths when the process starts, so changing
    the variable immediately before importing TorchCodec is too late. This is a
    CLI bootstrap; library users can set the same variable before Python starts.
    """

    if not _is_apple_silicon():
        return
    if os.environ.get(MACOS_FFMPEG_REEXEC_MARKER) == "1":
        return

    library_dir = _find_macos_ffmpeg_library_dir()
    if library_dir is None:
        return

    variable = "DYLD_FALLBACK_LIBRARY_PATH"
    current_paths = [
        path for path in os.environ.get(variable, "").split(os.pathsep) if path
    ]
    if str(library_dir) in current_paths:
        return

    environment = os.environ.copy()
    environment[variable] = os.pathsep.join([str(library_dir), *current_paths])
    environment[MACOS_FFMPEG_REEXEC_MARKER] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)


def _resolve_backend(backend: str) -> str:
    """Resolve ``auto`` while keeping the explicit backends deterministic."""

    if backend == "auto":
        return "mlx" if _is_apple_silicon() else "faster-whisper"
    if backend not in {"faster-whisper", "mlx"}:
        raise ValueError(f"Unsupported transcription backend: {backend}")
    if backend == "mlx" and not _is_apple_silicon():
        raise ValueError("The MLX backend requires a native Apple Silicon Mac")
    return backend


def _resolve_diarization_device(device: str) -> str:
    """Resolve and validate the requested pyannote/PyTorch device."""

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Speaker diarization requires PyTorch. Install the transcriber requirements."
        ) from exc

    if device not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported diarization device: {device}")

    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_built() and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested for diarization but is not available")
    if device == "mps":
        if not _is_apple_silicon():
            raise ValueError("MPS diarization requires a native Apple Silicon Mac")
        if not (torch.backends.mps.is_built() and torch.backends.mps.is_available()):
            raise ValueError("MPS was requested for diarization but is not available")
    return device


def _transcribe_faster_whisper(
    audio_path: Path, whisper_model: str, device: str, compute_type: str
) -> list[TranscriptSegment]:
    """Transcribe with the existing portable CTranslate2 backend."""

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "The faster-whisper backend is not installed. "
            "Install requirements-transcriber.txt."
        ) from exc

    print(f"▶ Loading faster-whisper model ({whisper_model})...")
    try:
        model = WhisperModel(whisper_model, device=device, compute_type=compute_type)
    except Exception as exc:
        raise RuntimeError(f"Failed to load faster-whisper model: {exc}") from exc

    print("▶ Transcribing audio with faster-whisper...")
    try:
        raw_segments, info = model.transcribe(
            str(audio_path),
            language="cs",
            vad_filter=True,  # Whisper invents text when it is given silence
        )
        segments = [
            TranscriptSegment(
                start=float(segment.start),
                end=float(segment.end),
                text=segment.text.strip(),
            )
            for segment in raw_segments
            if segment.text.strip()
        ]
    except Exception as exc:
        raise RuntimeError(f"Transcription failed: {exc}") from exc

    print(
        f"  Detected language: {info.language} "
        f"(probability: {info.language_probability:.2f})"
    )
    return segments


def _merge_speech_clips(
    clips: Iterable[tuple[int, int]], max_gap: int
) -> list[tuple[int, int]]:
    """Join speech clips separated by at most ``max_gap`` samples."""

    merged: list[tuple[int, int]] = []
    for start, end in clips:
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _load_speech(audio_path: Path):
    """Decode audio and locate speech, returning (samples, clips)."""

    try:
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import get_speech_timestamps
    except ImportError as exc:
        raise RuntimeError(
            "Voice detection requires faster-whisper. "
            "Install requirements-transcriber-apple.txt."
        ) from exc

    try:
        audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
        clips = [(clip["start"], clip["end"]) for clip in get_speech_timestamps(audio)]
    except Exception as exc:
        raise RuntimeError(f"Voice detection failed: {exc}") from exc
    return audio, _merge_speech_clips(clips, int(MAX_SPEECH_GAP * SAMPLE_RATE))


def _transcribe_mlx(audio_path: Path, whisper_model: str) -> list[TranscriptSegment]:
    """Transcribe through MLX/Metal on Apple Silicon."""

    if not _is_apple_silicon():
        raise ValueError("The MLX backend requires a native Apple Silicon Mac")

    try:
        import mlx_whisper
    except ImportError as exc:
        raise RuntimeError(
            "The MLX backend is not installed. "
            "Install requirements-transcriber-apple.txt."
        ) from exc

    model_id = MLX_MODEL_IDS[whisper_model]
    print(f"▶ Loading MLX Whisper model ({model_id})...")
    print("▶ Detecting speech...")
    audio, clips = _load_speech(audio_path)
    speech_seconds = sum(end - start for start, end in clips) / SAMPLE_RATE
    print(f"  Found {_format_timestamp(speech_seconds)} of speech")

    # Whisper invents text when it is given silence, so transcribe only speech.
    # mlx_whisper's clip_timestamps does not skip the gaps between clips, hence
    # one call per clip with its timestamps shifted back to the full recording.
    print("▶ Transcribing audio with MLX/Metal...")
    segments = []
    try:
        for index, (start, end) in enumerate(clips, 1):
            offset = start / SAMPLE_RATE
            print(f"  Clip {index}/{len(clips)} from {_format_timestamp(offset)}")
            result = mlx_whisper.transcribe(
                audio[start:end],
                path_or_hf_repo=model_id,
                language="cs",
                task="transcribe",
                verbose=None,
            )
            segments.extend(
                TranscriptSegment(
                    start=offset + float(segment["start"]),
                    end=offset + float(segment["end"]),
                    text=str(segment["text"]).strip(),
                )
                for segment in result.get("segments", [])
                if str(segment.get("text", "")).strip()
            )
    except Exception as exc:
        raise RuntimeError(f"MLX transcription failed: {exc}") from exc

    return segments


def _check_diarization_access(hf_token: str) -> None:
    """Fail early if the token cannot download the diarization model.

    Without this, a bad token shows up only after hours of transcription.
    """

    try:
        from huggingface_hub import auth_check
        from huggingface_hub.errors import RepositoryNotFoundError
    except ImportError as exc:
        raise RuntimeError(
            "Speaker diarization dependencies are not installed. "
            "Install the transcriber requirements."
        ) from exc

    print("▶ Checking access to the speaker diarization model...")
    try:
        auth_check(DIARIZATION_MODEL, token=hf_token)
    except RepositoryNotFoundError as exc:  # also covers gated access
        raise RuntimeError(
            f"HF_TOKEN has no access to {DIARIZATION_MODEL}. Check that the token "
            "is valid and accept the model's conditions at "
            f"https://huggingface.co/{DIARIZATION_MODEL}"
        ) from exc
    except Exception as exc:
        # The model may already be cached, so being offline is not fatal
        print(f"⚠ Could not verify model access ({exc}). Continuing...", file=sys.stderr)


def _load_diarization_pipeline(hf_token: str, device: str):
    """Load the current open-source pyannote pipeline on one device."""

    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Speaker diarization dependencies are not installed. "
            "Install the transcriber requirements."
        ) from exc

    print(f"▶ Loading speaker diarization model ({DIARIZATION_MODEL})...")
    try:
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=hf_token)
        if pipeline is None:
            raise RuntimeError(
                "Model loading returned no pipeline. Check the Hugging Face token "
                "and accept the model's user conditions."
            )
        pipeline.to(torch.device(device))
        return pipeline
    except Exception as exc:
        raise RuntimeError(f"Failed to load diarization model: {exc}") from exc


def _extract_speaker_turns(output) -> list[SpeakerTurn]:
    """Normalize pyannote 4.x output, preferring exclusive diarization."""

    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", None)
    if annotation is None:
        annotation = output

    return [
        SpeakerTurn(float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]


def _run_diarization(audio_path: Path, hf_token: str, device: str) -> list[SpeakerTurn]:
    """Run pyannote once on a resolved device."""

    pipeline = _load_diarization_pipeline(hf_token, device)
    print(f"▶ Identifying speakers on {device}...")
    try:
        return _extract_speaker_turns(pipeline(str(audio_path)))
    except Exception as exc:
        raise RuntimeError(f"Speaker diarization failed on {device}: {exc}") from exc


def _diarize_audio(
    audio_path: Path,
    hf_token: str,
    diarization_device: str,
    mps_fallback: str,
) -> list[SpeakerTurn]:
    """Diarize, optionally retrying an MPS failure on CPU."""

    if mps_fallback not in {"cpu", "error"}:
        raise ValueError(f"Unsupported MPS fallback: {mps_fallback}")

    if mps_fallback == "cpu":
        # This must be set before torch initializes its MPS backend.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    device = _resolve_diarization_device(diarization_device)
    try:
        return _run_diarization(audio_path, hf_token, device)
    except RuntimeError as exc:
        if device != "mps" or mps_fallback != "cpu":
            raise
        print(
            f"⚠ MPS diarization failed ({exc}). Retrying on CPU...",
            file=sys.stderr,
        )
        return _run_diarization(audio_path, hf_token, "cpu")


def _find_speaker(
    start_time: float,
    speaker_turns: Iterable[SpeakerTurn],
    end_time: float | None = None,
) -> str:
    """Choose the speaker with greatest overlap with a transcript segment."""

    speaker_turns = list(speaker_turns)
    end_time = end_time if end_time is not None else start_time
    if end_time < start_time:
        start_time, end_time = end_time, start_time

    best_speaker = "UNKNOWN"
    best_overlap = 0.0
    best_midpoint_distance = float("inf")
    segment_midpoint = (start_time + end_time) / 2

    for turn in speaker_turns:
        overlap = max(0.0, min(end_time, turn.end) - max(start_time, turn.start))
        midpoint_distance = abs(segment_midpoint - ((turn.start + turn.end) / 2))
        if overlap > best_overlap or (
            overlap == best_overlap
            and overlap > 0
            and midpoint_distance < best_midpoint_distance
        ):
            best_speaker = turn.speaker
            best_overlap = overlap
            best_midpoint_distance = midpoint_distance

    # Preserve useful behavior for a point timestamp passed by API callers.
    if end_time == start_time and best_speaker == "UNKNOWN":
        for turn in speaker_turns:
            if turn.start <= start_time <= turn.end:
                return turn.speaker

    return best_speaker


def _write_transcript(
    output_path: Path,
    segments: Iterable[TranscriptSegment],
    speaker_turns: Iterable[SpeakerTurn],
) -> None:
    """Write the stable transcript format consumed by the analyzer."""

    turns = list(speaker_turns)
    with output_path.open("w", encoding="utf-8") as output_file:
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            speaker = _find_speaker(segment.start, turns, segment.end)
            timestamp = _format_timestamp(segment.start)
            output_file.write(f"[{timestamp}] {speaker}:\n{text}\n\n")


def _checkpoint_path(output_path: Path) -> Path:
    """Return where raw speech recognition is kept next to the transcript."""

    return output_path.with_suffix(".raw.json")


def _save_segments(path: Path, segments: Iterable[TranscriptSegment]) -> None:
    path.write_text(
        json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def _load_segments(path: Path) -> list[TranscriptSegment]:
    if not path.exists():
        raise FileNotFoundError(
            f"No saved speech recognition at {path}. Run without --diarize-only first."
        )
    return [
        TranscriptSegment(**item)
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]


def transcribe_audio(
    audio_path,
    output_path,
    whisper_model,
    hf_token,
    device="cpu",
    compute_type="int8",
    backend="faster-whisper",
    diarization_device="cpu",
    mps_fallback="cpu",
    diarize_only=False,
):
    """Transcribe an audio file, identify speakers, and write annotations.

    With ``diarize_only``, speech recognition is loaded from the checkpoint of
    an earlier run and only speaker identification is repeated.
    """

    audio_path = Path(audio_path)
    output_path = Path(output_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not hf_token:
        raise ValueError("HF_TOKEN is required for speaker diarization")
    if whisper_model not in WHISPER_MODELS:
        raise ValueError(f"Unsupported Whisper model: {whisper_model}")
    if mps_fallback not in {"cpu", "error"}:
        raise ValueError(f"Unsupported MPS fallback: {mps_fallback}")

    # MLX Whisper may import torch indirectly, so configure fallback before
    # loading either backend rather than waiting until diarization starts.
    if mps_fallback == "cpu":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    resolved_backend = None if diarize_only else _resolve_backend(backend)
    resolved_diarization_device = _resolve_diarization_device(diarization_device)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_path = _checkpoint_path(output_path)

    if diarize_only:
        print(f"▶ Loading saved speech recognition from {checkpoint_path}...")
        segments = _load_segments(checkpoint_path)
    elif resolved_backend == "mlx":
        try:
            segments = _transcribe_mlx(audio_path, whisper_model)
        except RuntimeError as exc:
            if backend != "auto":
                raise
            print(
                f"⚠ Automatic MLX selection failed ({exc}). "
                "Falling back to faster-whisper...",
                file=sys.stderr,
            )
            segments = _transcribe_faster_whisper(
                audio_path, whisper_model, device, compute_type
            )
    else:
        segments = _transcribe_faster_whisper(
            audio_path, whisper_model, device, compute_type
        )

    if not diarize_only:
        print(f"▶ Saving transcription checkpoint to {output_path}...")
        _save_segments(checkpoint_path, segments)
        _write_transcript(output_path, segments, [])

    turns = _diarize_audio(
        audio_path, hf_token, resolved_diarization_device, mps_fallback
    )

    print(f"▶ Adding speaker annotations to {output_path}...")
    _write_transcript(output_path, segments, turns)
    print("✅ Transcription complete!")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe audio with timestamped speaker diarization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Portable CPU backend
  python transcribe.py -i meeting.m4a -o transcript.txt --model medium

  # Apple Silicon: MLX transcription and MPS diarization
  python transcribe.py -i meeting.m4a -o transcript.txt \\
    --backend mlx --model large-v3 --diarization-device mps

Environment variables:
  HF_TOKEN         Hugging Face token required by pyannote
  WHISPER_MODEL    Default Whisper model size
        """,
    )
    parser.add_argument("--audio", "-i", type=Path, required=True)
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=["faster-whisper", "mlx", "auto"],
        default=DEFAULT_BACKEND,
        help="ASR backend (default: faster-whisper)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
        choices=WHISPER_MODELS,
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=DEFAULT_DEVICE,
        help="faster-whisper device; ignored by MLX (default: cpu)",
    )
    parser.add_argument(
        "--compute-type",
        choices=["int8", "float16", "float32"],
        default=DEFAULT_COMPUTE_TYPE,
        help="faster-whisper precision; ignored by MLX (default: int8)",
    )
    parser.add_argument(
        "--diarization-device",
        choices=["auto", "cpu", "cuda", "mps"],
        default=DEFAULT_DIARIZATION_DEVICE,
        help="pyannote device (default: cpu)",
    )
    parser.add_argument(
        "--mps-fallback",
        choices=["cpu", "error"],
        default=DEFAULT_MPS_FALLBACK,
        help="what to do if MPS diarization fails (default: cpu)",
    )
    parser.add_argument(
        "--diarize-only",
        action="store_true",
        help="redo only speaker identification, using the saved speech recognition",
    )
    return parser


def main() -> None:
    _ensure_macos_ffmpeg_library_path()
    parser = _build_parser()
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        parser.error(
            "HF_TOKEN is required. Create one at "
            "https://huggingface.co/settings/tokens"
        )

    try:
        if not args.audio.exists():
            raise FileNotFoundError(f"Audio file not found: {args.audio}")
        _check_diarization_access(hf_token)
        transcribe_audio(
            audio_path=args.audio,
            output_path=args.output,
            whisper_model=args.model,
            hf_token=hf_token,
            device=args.device,
            compute_type=args.compute_type,
            backend=args.backend,
            diarization_device=args.diarization_device,
            mps_fallback=args.mps_fallback,
            diarize_only=args.diarize_only,
        )
    except Exception as exc:
        print(f"❌ Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
