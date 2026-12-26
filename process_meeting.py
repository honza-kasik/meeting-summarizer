"""
Complete meeting processing pipeline.

Processes audio recordings through the entire pipeline:
1. Transcription (audio → text with speaker diarization)
2. Analysis (text → structured topics)
3. Article generation (topics → LLM prompt + Jekyll draft)

This is the main entry point for processing meeting recordings.
"""

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path
from datetime import datetime


# =========================
# CONFIG
# =========================

# Script paths
REPO_ROOT = Path(__file__).resolve().parent
TRANSCRIBER_SCRIPT = REPO_ROOT / "transcriber/transcribe.py"
ANALYZER_SCRIPT = REPO_ROOT / "analyzer/analyze_meeting_topics.py"
ARTICLE_GENERATOR_SCRIPT = REPO_ROOT / "article-generator/generate_meeting_article.py"

# Default output directory
DEFAULT_OUTPUT_DIR = Path("output")


# Packages each step imports, checked before hours of transcription start
ANALYSIS_MODULES = ("hdbscan", "pandas", "sklearn", "tqdm", "ufal.morphodita", "yaml")
DIARIZATION_MODULES = ("torch", "pyannote.audio")
BACKEND_MODULES = {
    "faster-whisper": ("faster_whisper",),
    "mlx": ("mlx_whisper", "faster_whisper"),
    "auto": ("faster_whisper",),
}


# =========================
# PREFLIGHT CHECKS
# =========================


def _is_installed(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def check_dependencies(backend, skip_transcription, skip_analysis, diarize_only):
    """
    Check that every package needed by the requested steps is installed.

    Raises:
        RuntimeError: If any package is missing, with advice on how to fix it
    """
    modules = ["yaml"]
    if not skip_transcription:
        modules += DIARIZATION_MODULES
        if not diarize_only:
            modules += BACKEND_MODULES[backend]
    if not skip_analysis:
        modules += ANALYSIS_MODULES

    missing = sorted({module for module in modules if not _is_installed(module)})
    if not missing:
        return

    message = f"Missing Python packages: {', '.join(missing)} (using {sys.executable})."
    venv_python = REPO_ROOT / "venv/bin/python"
    if venv_python.exists() and Path(sys.prefix).resolve() != (REPO_ROOT / "venv").resolve():
        message += f"\n   Run the same command with {venv_python} instead."
    else:
        message += "\n   Install them with ./setup_env.sh."
    raise RuntimeError(message)


# =========================
# PIPELINE STEPS
# =========================


def build_transcription_command(
    audio_file,
    transcript_file,
    whisper_model="medium",
    device="cpu",
    compute_type="int8",
    backend="faster-whisper",
    diarization_device="cpu",
    mps_fallback="cpu",
    diarize_only=False,
):
    """Build the transcriber subprocess command."""

    command = [
        sys.executable,
        str(TRANSCRIBER_SCRIPT),
        "--audio",
        str(audio_file),
        "--output",
        str(transcript_file),
        "--backend",
        backend,
        "--model",
        whisper_model,
        "--device",
        device,
        "--compute-type",
        compute_type,
        "--diarization-device",
        diarization_device,
        "--mps-fallback",
        mps_fallback,
    ]
    if diarize_only:
        command.append("--diarize-only")
    return command


def run_transcription(
    audio_file,
    output_dir,
    whisper_model="medium",
    device="cpu",
    compute_type="int8",
    backend="faster-whisper",
    diarization_device="cpu",
    mps_fallback="cpu",
    diarize_only=False,
):
    """
    Run transcription step.

    Args:
        audio_file: Path to input audio file
        output_dir: Output directory path
        whisper_model: Whisper model size
        device: Device used by faster-whisper (cpu/cuda)
        compute_type: Compute type (int8/float16/float32)
        backend: Transcription backend (faster-whisper/mlx/auto)
        diarization_device: Device used by pyannote (auto/cpu/cuda/mps)
        mps_fallback: Retry MPS diarization on CPU or fail
        diarize_only: Reuse saved speech recognition, redo only speakers

    Returns:
        Path: Path to generated transcript file

    Raises:
        RuntimeError: If transcription fails
    """
    transcript_file = output_dir / "transcript.txt"

    print("\n" + "=" * 60)
    print("STEP 1/3: TRANSCRIPTION")
    print("=" * 60)
    print(f"Input: {audio_file}")
    print(f"Output: {transcript_file}")
    print(f"Backend: {backend}")
    print(f"Model: {whisper_model}")
    print(f"ASR device: {device}")
    print(f"Diarization device: {diarization_device}")
    print()

    cmd = build_transcription_command(
        audio_file=audio_file,
        transcript_file=transcript_file,
        whisper_model=whisper_model,
        device=device,
        compute_type=compute_type,
        backend=backend,
        diarization_device=diarization_device,
        mps_fallback=mps_fallback,
        diarize_only=diarize_only,
    )

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Transcription failed with exit code {result.returncode}")

    if not transcript_file.exists():
        raise RuntimeError(f"Transcript file not created: {transcript_file}")

    print(f"\n✅ Transcription complete: {transcript_file}")
    return transcript_file


def run_analysis(transcript_file, output_dir, corrections=None, video_url=None):
    """
    Run analysis step.

    Args:
        transcript_file: Path to transcript file
        output_dir: Output directory path
        corrections: Transcription corrections YAML (default: analyzer's own)
        video_url: Video of the meeting, for links to exact moments

    Returns:
        Path: Path to generated llm_input.json file

    Raises:
        RuntimeError: If analysis fails
    """
    llm_input_file = output_dir / "llm_input.json"

    print("\n" + "=" * 60)
    print("STEP 2/3: ANALYSIS")
    print("=" * 60)
    print(f"Input: {transcript_file}")
    print(f"Output: {output_dir}")
    print()

    cmd = [
        sys.executable,
        str(ANALYZER_SCRIPT),
        "--file",
        str(transcript_file),
        "--outdir",
        str(output_dir),
    ]
    if corrections:
        cmd += ["--corrections", str(corrections)]
    if video_url:
        cmd += ["--video-url", video_url]

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Analysis failed with exit code {result.returncode}")

    if not llm_input_file.exists():
        raise RuntimeError(f"LLM input file not created: {llm_input_file}")

    print(f"\n✅ Analysis complete: {llm_input_file}")
    return llm_input_file


def run_article_generation(
    llm_input_file, output_dir, meeting_date, meeting_number, layout="meeting"
):
    """
    Run article generation step.

    Args:
        llm_input_file: Path to llm_input.json
        output_dir: Output directory path
        meeting_date: Meeting date (YYYY-MM-DD)
        meeting_number: Meeting sequence number
        layout: Jekyll layout name

    Returns:
        dict: Paths to generated files (prompt_path, jekyll_path)

    Raises:
        RuntimeError: If article generation fails
    """
    print("\n" + "=" * 60)
    print("STEP 3/3: ARTICLE GENERATION")
    print("=" * 60)
    print(f"Input: {llm_input_file}")
    print(f"Date: {meeting_date}")
    print(f"Number: {meeting_number}")
    print(f"Output: {output_dir}")
    print()

    cmd = [
        sys.executable,
        str(ARTICLE_GENERATOR_SCRIPT),
        "--topics",
        str(llm_input_file),
        "--date",
        meeting_date,
        "--number",
        str(meeting_number),
        "--outdir",
        str(output_dir),
        "--layout",
        layout,
    ]

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Article generation failed with exit code {result.returncode}"
        )

    prompt_file = output_dir / "llm_prompt.txt"
    jekyll_file = output_dir / "jekyll_draft.md"

    if not prompt_file.exists():
        raise RuntimeError(f"LLM prompt file not created: {prompt_file}")
    if not jekyll_file.exists():
        raise RuntimeError(f"Jekyll draft file not created: {jekyll_file}")

    print(f"\n✅ Article generation complete")
    return {"prompt_path": prompt_file, "jekyll_path": jekyll_file}


# =========================
# MAIN PIPELINE
# =========================


def process_meeting(
    audio_file,
    meeting_date,
    meeting_number,
    output_dir=None,
    whisper_model="medium",
    device="cpu",
    compute_type="int8",
    layout="meeting",
    skip_transcription=False,
    skip_analysis=False,
    backend="faster-whisper",
    diarization_device="cpu",
    mps_fallback="cpu",
    corrections=None,
    diarize_only=False,
    video_url=None,
):
    """
    Run complete meeting processing pipeline.

    Args:
        audio_file: Path to input audio file
        meeting_date: Meeting date in YYYY-MM-DD format
        meeting_number: Meeting sequence number
        output_dir: Output directory (default: ./output)
        whisper_model: Whisper model size
        device: Device for transcription (cpu/cuda)
        compute_type: Compute type (int8/float16/float32)
        layout: Jekyll layout name
        skip_transcription: Skip transcription step (use existing transcript)
        skip_analysis: Skip analysis step (use existing analysis)
        backend: Transcription backend (faster-whisper/mlx/auto)
        diarization_device: Device used by pyannote (auto/cpu/cuda/mps)
        mps_fallback: Retry MPS diarization on CPU or fail
        corrections: Transcription corrections YAML (default: analyzer's own)
        diarize_only: Reuse saved speech recognition, redo only speakers
        video_url: Video of the meeting, for links to exact moments

    Returns:
        dict: Paths to all generated files

    Raises:
        FileNotFoundError: If input file doesn't exist
        ValueError: If parameters are invalid
        RuntimeError: If any pipeline step fails
    """
    audio_file = Path(audio_file)
    output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR

    # Validate inputs
    if not skip_transcription and not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    try:
        datetime.strptime(meeting_date, "%Y-%m-%d")
    except ValueError:
        raise ValueError(f"Invalid date format: {meeting_date}. Use YYYY-MM-DD.")

    if meeting_number < 1:
        raise ValueError(f"Meeting number must be positive: {meeting_number}")

    check_dependencies(backend, skip_transcription, skip_analysis, diarize_only)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("MEETING PROCESSING PIPELINE")
    print("=" * 60)
    print(f"Audio: {audio_file}")
    print(f"Date: {meeting_date}")
    print(f"Meeting: #{meeting_number}")
    print(f"Output: {output_dir}")
    print("=" * 60)

    results = {}

    # Step 1: Transcription
    if skip_transcription:
        transcript_file = output_dir / "transcript.txt"
        print(f"\n⏭️  Skipping transcription, using: {transcript_file}")
        if not transcript_file.exists():
            raise FileNotFoundError(f"Transcript file not found: {transcript_file}")
    else:
        transcript_file = run_transcription(
            audio_file=audio_file,
            output_dir=output_dir,
            whisper_model=whisper_model,
            device=device,
            compute_type=compute_type,
            backend=backend,
            diarization_device=diarization_device,
            mps_fallback=mps_fallback,
            diarize_only=diarize_only,
        )
    results["transcript"] = str(transcript_file)

    # Step 2: Analysis
    if skip_analysis:
        llm_input_file = output_dir / "llm_input.json"
        print(f"\n⏭️  Skipping analysis, using: {llm_input_file}")
        if not llm_input_file.exists():
            raise FileNotFoundError(f"LLM input file not found: {llm_input_file}")
    else:
        llm_input_file = run_analysis(
            transcript_file=transcript_file,
            output_dir=output_dir,
            corrections=corrections,
            video_url=video_url,
        )
    results["llm_input"] = str(llm_input_file)

    # Step 3: Article Generation
    article_files = run_article_generation(
        llm_input_file=llm_input_file,
        output_dir=output_dir,
        meeting_date=meeting_date,
        meeting_number=meeting_number,
        layout=layout,
    )
    results.update(article_files)

    # Final summary
    print("\n" + "=" * 60)
    print("✅ PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\n📁 Output directory: {output_dir}")
    print(f"\n📄 Generated files:")
    print(f"  - Transcript:    {results['transcript']}")
    print(f"  - LLM Input:     {results['llm_input']}")
    print(f"  - LLM Prompt:    {results['prompt_path']}")
    print(f"  - Jekyll Draft:  {results['jekyll_path']}")

    print(f"\n⚡ Next steps:")
    print(f"  1. Send {output_dir}/llm_prompt.txt to your preferred LLM")
    print(f"  2. Copy LLM output into {output_dir}/jekyll_draft.md")
    print(f"  3. Review and publish")

    return results


def main():
    """
    Main entry point for meeting processing pipeline.

    Processes meeting recordings from audio to article draft in a single command.

    Command line arguments:
        --audio, -i: Input audio file (required)
        --date, -d: Meeting date YYYY-MM-DD (required)
        --number, -n: Meeting sequence number (required)
        --outdir, -o: Output directory (default: ./output)
        --backend: Transcription backend (default: faster-whisper)
        --model: Whisper model size (default: medium)
        --device: faster-whisper device cpu/cuda (default: cpu)
        --compute-type: Compute precision (default: int8)
        --diarization-device: pyannote device (default: cpu)
        --mps-fallback: Retry failed MPS diarization on CPU (default: cpu)
        --corrections: Transcription corrections YAML (default: Litovel)
        --video-url: Video of the meeting; adds links to exact moments
        --layout: Jekyll layout (default: meeting)
        --diarize-only: Redo only speaker identification
        --skip-transcription: Skip transcription step
        --skip-analysis: Skip analysis step

    Pipeline steps:
        1. Transcription: audio → timestamped transcript with speakers
        2. Analysis: transcript → topics with metadata
        3. Article generation: topics → LLM prompt + Jekyll draft
    """
    parser = argparse.ArgumentParser(
        description="Process meeting audio through complete pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage - process complete meeting
  python process_meeting.py \\
    --audio input/meeting.opus \\
    --date 2025-01-15 \\
    --number 23

  # Use GPU for faster transcription
  python process_meeting.py \\
    -i input/meeting.opus \\
    -d 2025-01-15 \\
    -n 23 \\
    --device cuda

  # Apple Silicon acceleration
  python process_meeting.py \\
    -i input/meeting.m4a \\
    -d 2025-01-15 \\
    -n 23 \\
    --backend mlx \\
    --model large-v3 \\
    --diarization-device mps

  # Skip transcription (if already done)
  python process_meeting.py \\
    -i input/meeting.opus \\
    -d 2025-01-15 \\
    -n 23 \\
    --skip-transcription

  # Custom output directory
  python process_meeting.py \\
    -i input/meeting.opus \\
    -d 2025-01-15 \\
    -n 23 \\
    -o meetings/meeting-23/

Pipeline:
  [Audio] → Transcriber → [Transcript] → Analyzer → [Topics] → Article Gen → [Draft]

Output files:
  - transcript.txt: Timestamped transcript with speaker labels
  - topics.json: Full topic analysis with metadata
  - sections.json, sections.md: Complete transcript divided by votes
  - llm_input.json: Filtered topics for LLM
  - llm_prompt.txt: Structured prompt for LLM
  - jekyll_draft.md: Jekyll page template

Time estimates (2 hour audio on CPU):
  - Transcription: 10-12 hours
  - Analysis: 2-5 minutes
  - Article generation: < 1 second
        """,
    )

    parser.add_argument(
        "--audio", "-i", type=Path, required=True, help="Input audio file"
    )

    parser.add_argument(
        "--date", "-d", type=str, required=True, help="Meeting date (YYYY-MM-DD)"
    )

    parser.add_argument(
        "--number", "-n", type=int, required=True, help="Meeting sequence number"
    )

    parser.add_argument(
        "--outdir",
        "-o",
        type=Path,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )

    parser.add_argument(
        "--backend",
        type=str,
        default="faster-whisper",
        choices=["faster-whisper", "mlx", "auto"],
        help="Transcription backend (default: faster-whisper)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="medium",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size (default: medium)",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for transcription (default: cpu)",
    )

    parser.add_argument(
        "--compute-type",
        type=str,
        default="int8",
        choices=["int8", "float16", "float32"],
        help="Compute precision (default: int8)",
    )

    parser.add_argument(
        "--diarization-device",
        type=str,
        default="cpu",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device for speaker diarization (default: cpu)",
    )

    parser.add_argument(
        "--mps-fallback",
        type=str,
        default="cpu",
        choices=["cpu", "error"],
        help="If MPS diarization fails, retry on CPU or error (default: cpu)",
    )

    parser.add_argument(
        "--corrections",
        type=Path,
        help="YAML file with transcription corrections (default: Litovel)",
    )

    parser.add_argument(
        "--video-url",
        help="Video of the meeting; adds links to exact moments to llm_input.json",
    )

    parser.add_argument(
        "--layout",
        type=str,
        default="meeting",
        help="Jekyll layout name (default: meeting)",
    )

    transcription_mode = parser.add_mutually_exclusive_group()
    transcription_mode.add_argument(
        "--diarize-only",
        action="store_true",
        help="Redo only speaker identification, using the saved speech recognition",
    )
    transcription_mode.add_argument(
        "--skip-transcription",
        action="store_true",
        help="Skip transcription step (use existing transcript.txt)",
    )

    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip analysis step (use existing llm_input.json)",
    )

    args = parser.parse_args()

    # Check that required scripts exist
    missing_scripts = []
    for script in [TRANSCRIBER_SCRIPT, ANALYZER_SCRIPT, ARTICLE_GENERATOR_SCRIPT]:
        if not script.exists():
            missing_scripts.append(str(script))

    if missing_scripts:
        print("❌ Error: Required scripts not found:", file=sys.stderr)
        for script in missing_scripts:
            print(f"  - {script}", file=sys.stderr)
        sys.exit(1)

    # Run pipeline
    try:
        process_meeting(
            audio_file=args.audio,
            meeting_date=args.date,
            meeting_number=args.number,
            output_dir=args.outdir,
            whisper_model=args.model,
            device=args.device,
            compute_type=args.compute_type,
            backend=args.backend,
            diarization_device=args.diarization_device,
            mps_fallback=args.mps_fallback,
            corrections=args.corrections,
            diarize_only=args.diarize_only,
            video_url=args.video_url,
            layout=args.layout,
            skip_transcription=args.skip_transcription,
            skip_analysis=args.skip_analysis,
        )
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
