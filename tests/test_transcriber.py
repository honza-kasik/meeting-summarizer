import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, relative_path):
    module_path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


transcriber = _load_module("meeting_transcriber", "transcriber/transcribe.py")
process_meeting = _load_module("meeting_process", "process_meeting.py")


class FakeAnnotation:
    def __init__(self, turns):
        self.turns = turns

    def itertracks(self, yield_label=False):
        assert yield_label
        for start, end, speaker in self.turns:
            yield SimpleNamespace(start=start, end=end), None, speaker


class TranscriberTests(unittest.TestCase):
    def test_detects_apple_silicon(self):
        self.assertTrue(transcriber._is_apple_silicon("Darwin", "arm64"))
        self.assertFalse(transcriber._is_apple_silicon("Darwin", "x86_64"))
        self.assertFalse(transcriber._is_apple_silicon("Linux", "aarch64"))

    def test_auto_backend_selects_mlx_only_on_apple_silicon(self):
        with patch.object(transcriber, "_is_apple_silicon", return_value=True):
            self.assertEqual(transcriber._resolve_backend("auto"), "mlx")
        with patch.object(transcriber, "_is_apple_silicon", return_value=False):
            self.assertEqual(transcriber._resolve_backend("auto"), "faster-whisper")

    def test_explicit_mlx_rejects_unsupported_platform(self):
        with patch.object(transcriber, "_is_apple_silicon", return_value=False):
            with self.assertRaisesRegex(ValueError, "Apple Silicon"):
                transcriber._resolve_backend("mlx")

    def test_macos_cli_reexec_adds_homebrew_ffmpeg_library_path(self):
        with patch.object(transcriber, "_is_apple_silicon", return_value=True):
            with patch.object(
                transcriber,
                "_find_macos_ffmpeg_library_dir",
                return_value=Path("/opt/homebrew/lib"),
            ):
                with patch.dict(
                    transcriber.os.environ,
                    {
                        "DYLD_FALLBACK_LIBRARY_PATH": "/existing/lib",
                        transcriber.MACOS_FFMPEG_REEXEC_MARKER: "0",
                    },
                    clear=True,
                ):
                    with patch.object(transcriber.os, "execve") as execve:
                        transcriber._ensure_macos_ffmpeg_library_path()

        environment = execve.call_args.args[2]
        self.assertEqual(
            environment["DYLD_FALLBACK_LIBRARY_PATH"],
            "/opt/homebrew/lib:/existing/lib",
        )
        self.assertEqual(environment[transcriber.MACOS_FFMPEG_REEXEC_MARKER], "1")

    def test_mlx_backend_normalizes_segments_and_model_name(self):
        fake_mlx = Mock()
        fake_mlx.transcribe.return_value = {
            "language": "cs",
            "segments": [
                {"start": 1, "end": 4.5, "text": " Dobrý den. "},
                {"start": 5, "end": 6, "text": "  "},
            ],
        }
        with patch.object(transcriber, "_is_apple_silicon", return_value=True):
            with patch.dict(sys.modules, {"mlx_whisper": fake_mlx}):
                with patch.object(
                    transcriber, "_load_speech", return_value=([0] * 16000, [(0, 16000)])
                ):
                    segments = transcriber._transcribe_mlx(
                        Path("meeting.m4a"), "large-v3"
                    )

        self.assertEqual(
            segments,
            [transcriber.TranscriptSegment(1.0, 4.5, "Dobrý den.")],
        )
        self.assertEqual(
            fake_mlx.transcribe.call_args.kwargs["path_or_hf_repo"],
            "mlx-community/whisper-large-v3-mlx",
        )
        self.assertEqual(fake_mlx.transcribe.call_args.kwargs["language"], "cs")

    def test_mlx_transcribes_only_speech_and_restores_timestamps(self):
        fake_mlx = Mock()
        fake_mlx.transcribe.return_value = {
            "segments": [{"start": 1, "end": 2, "text": "Bod."}]
        }
        rate = transcriber.SAMPLE_RATE
        audio = list(range(100 * rate))
        clips = [(10 * rate, 20 * rate), (60 * rate, 65 * rate)]
        with patch.object(transcriber, "_is_apple_silicon", return_value=True):
            with patch.dict(sys.modules, {"mlx_whisper": fake_mlx}):
                with patch.object(
                    transcriber, "_load_speech", return_value=(audio, clips)
                ):
                    segments = transcriber._transcribe_mlx(Path("a.m4a"), "tiny")

        self.assertEqual([(s.start, s.end) for s in segments], [(11, 12), (61, 62)])
        sent = [c.args[0] for c in fake_mlx.transcribe.call_args_list]
        self.assertEqual([len(clip) for clip in sent], [10 * rate, 5 * rate])
        self.assertEqual(sent[1][0], 60 * rate)

    def test_speech_clips_merge_only_across_short_gaps(self):
        self.assertEqual(
            transcriber._merge_speech_clips([(0, 10), (15, 20), (26, 30)], 5),
            [(0, 20), (26, 30)],
        )

    def test_faster_whisper_filters_silence(self):
        fake = Mock()
        fake.WhisperModel.return_value.transcribe.return_value = (
            [],
            SimpleNamespace(language="cs", language_probability=1.0),
        )
        with patch.dict(sys.modules, {"faster_whisper": fake}):
            transcriber._transcribe_faster_whisper(Path("a"), "tiny", "cpu", "int8")

        kwargs = fake.WhisperModel.return_value.transcribe.call_args.kwargs
        self.assertTrue(kwargs["vad_filter"])

    def test_exclusive_diarization_is_preferred(self):
        regular = FakeAnnotation([(0, 5, "REGULAR")])
        exclusive = FakeAnnotation([(0, 5, "EXCLUSIVE")])
        output = SimpleNamespace(
            speaker_diarization=regular,
            exclusive_speaker_diarization=exclusive,
        )

        turns = transcriber._extract_speaker_turns(output)

        self.assertEqual(turns, [transcriber.SpeakerTurn(0.0, 5.0, "EXCLUSIVE")])

    def test_speaker_assignment_uses_greatest_overlap(self):
        turns = [
            transcriber.SpeakerTurn(0, 6, "SPEAKER_00"),
            transcriber.SpeakerTurn(6, 20, "SPEAKER_01"),
        ]

        self.assertEqual(transcriber._find_speaker(4, turns, 12), "SPEAKER_01")
        self.assertEqual(transcriber._find_speaker(30, turns, 35), "UNKNOWN")

    def test_point_timestamp_compatibility(self):
        turns = (transcriber.SpeakerTurn(5, 10, "SPEAKER_02") for _ in [0])
        self.assertEqual(transcriber._find_speaker(7, turns), "SPEAKER_02")

    def test_transcript_format_remains_analyzer_compatible(self):
        segments = [transcriber.TranscriptSegment(65, 69, "Dobrý večer.")]
        turns = [transcriber.SpeakerTurn(60, 70, "SPEAKER_00")]

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "transcript.txt"
            transcriber._write_transcript(output, segments, turns)
            content = output.read_text(encoding="utf-8")

        self.assertEqual(content, "[0:01:05] SPEAKER_00:\nDobrý večer.\n\n")

    def test_failed_mps_diarization_retries_on_cpu(self):
        expected = [transcriber.SpeakerTurn(0, 1, "SPEAKER_00")]
        with patch.object(
            transcriber, "_resolve_diarization_device", return_value="mps"
        ):
            with patch.object(
                transcriber,
                "_run_diarization",
                side_effect=[RuntimeError("unsupported MPS operation"), expected],
            ) as run:
                actual = transcriber._diarize_audio(
                    Path("meeting.m4a"), "token", "mps", "cpu"
                )

        self.assertEqual(actual, expected)
        self.assertEqual(
            run.call_args_list,
            [
                call(Path("meeting.m4a"), "token", "mps"),
                call(Path("meeting.m4a"), "token", "cpu"),
            ],
        )

    def test_auto_backend_retries_with_faster_whisper(self):
        segments = [transcriber.TranscriptSegment(0, 1, "Text")]
        turns = [transcriber.SpeakerTurn(0, 1, "SPEAKER_00")]
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "meeting.m4a"
            audio.touch()
            output = Path(directory) / "transcript.txt"
            with patch.object(
                transcriber, "_resolve_backend", return_value="mlx"
            ), patch.object(
                transcriber, "_resolve_diarization_device", return_value="cpu"
            ):
                with patch.object(
                    transcriber,
                    "_transcribe_mlx",
                    side_effect=RuntimeError("Metal unavailable"),
                ):
                    with patch.object(
                        transcriber,
                        "_transcribe_faster_whisper",
                        return_value=segments,
                    ) as portable:
                        with patch.object(
                            transcriber, "_diarize_audio", return_value=turns
                        ):
                            transcriber.transcribe_audio(
                                audio,
                                output,
                                "medium",
                                "token",
                                backend="auto",
                            )

        portable.assert_called_once()

    def test_transcription_is_saved_before_diarization_failure(self):
        segments = [transcriber.TranscriptSegment(65, 69, "Dobrý večer.")]
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "meeting.m4a"
            audio.touch()
            output = Path(directory) / "transcript.txt"
            with patch.object(
                transcriber, "_resolve_diarization_device", return_value="cpu"
            ):
                with patch.object(
                    transcriber,
                    "_transcribe_faster_whisper",
                    return_value=segments,
                ):
                    with patch.object(
                        transcriber,
                        "_diarize_audio",
                        side_effect=RuntimeError("diarization failed"),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "diarization failed"):
                            transcriber.transcribe_audio(
                                audio,
                                output,
                                "medium",
                                "token",
                            )

            content = output.read_text(encoding="utf-8")

        self.assertEqual(content, "[0:01:05] UNKNOWN:\nDobrý večer.\n\n")

    def test_diarize_only_reuses_saved_speech_recognition(self):
        segments = [transcriber.TranscriptSegment(65.5, 69, "Dobrý večer.")]
        turns = [transcriber.SpeakerTurn(60, 70, "SPEAKER_00")]
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "meeting.m4a"
            audio.touch()
            output = Path(directory) / "transcript.txt"
            with patch.object(
                transcriber, "_resolve_diarization_device", return_value="cpu"
            ), patch.object(
                transcriber, "_transcribe_faster_whisper", return_value=segments
            ) as recognize, patch.object(
                transcriber,
                "_diarize_audio",
                side_effect=[RuntimeError("diarization failed"), turns],
            ):
                with self.assertRaises(RuntimeError):
                    transcriber.transcribe_audio(audio, output, "medium", "token")
                transcriber.transcribe_audio(
                    audio, output, "medium", "token", diarize_only=True
                )
            content = output.read_text(encoding="utf-8")

        recognize.assert_called_once()
        self.assertEqual(content, "[0:01:05] SPEAKER_00:\nDobrý večer.\n\n")

    def test_diarize_only_needs_a_saved_checkpoint(self):
        with self.assertRaisesRegex(FileNotFoundError, "without --diarize-only"):
            transcriber._load_segments(Path("missing.raw.json"))

    def test_token_without_model_access_fails_early(self):
        class NotFound(Exception):
            pass

        hub = Mock()
        errors = SimpleNamespace(RepositoryNotFoundError=NotFound)
        modules = {"huggingface_hub": hub, "huggingface_hub.errors": errors}
        with patch.dict(sys.modules, modules):
            hub.auth_check.side_effect = NotFound()
            with self.assertRaisesRegex(RuntimeError, "accept the model's conditions"):
                transcriber._check_diarization_access("token")
            hub.auth_check.side_effect = OSError("offline")
            transcriber._check_diarization_access("token")

    def test_missing_packages_are_reported_before_the_pipeline_starts(self):
        with patch.object(
            process_meeting, "_is_installed", side_effect=lambda m: m != "mlx_whisper"
        ):
            with self.assertRaisesRegex(RuntimeError, "mlx_whisper"):
                process_meeting.check_dependencies("mlx", False, False, False)
            process_meeting.check_dependencies("mlx", True, False, False)
            process_meeting.check_dependencies("mlx", False, False, True)

    def test_pipeline_scripts_do_not_depend_on_working_directory(self):
        self.assertTrue(process_meeting.TRANSCRIBER_SCRIPT.is_absolute())
        self.assertTrue(process_meeting.TRANSCRIBER_SCRIPT.exists())

    def test_complete_pipeline_forwards_backend_options(self):
        command = process_meeting.build_transcription_command(
            audio_file=Path("meeting.m4a"),
            transcript_file=Path("output/transcript.txt"),
            whisper_model="large-v3",
            backend="mlx",
            diarization_device="mps",
            mps_fallback="cpu",
        )

        self.assertIn("--backend", command)
        self.assertEqual(command[command.index("--backend") + 1], "mlx")
        self.assertEqual(command[command.index("--diarization-device") + 1], "mps")
        self.assertEqual(command[command.index("--mps-fallback") + 1], "cpu")


if __name__ == "__main__":
    unittest.main()
