import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyzer = _load_module("analyzer_under_test", "analyzer/analyze_meeting_topics.py")
generator = _load_module(
    "generator_under_test", "article-generator/generate_meeting_article.py"
)


def _topic(topic_id, start, minutes):
    return {
        "topic_id": topic_id,
        "time_minutes": minutes,
        "time_range": f"{start}",
        "start_minute": start,
        "end_minute": start + minutes,
        "topic_type": "discussion",
        "topic_hint": "",
        "discussion_intensity": "low",
        "top_lemmas": [f"slovo{topic_id}"],
    }


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.correct = analyzer._build_corrector(
            analyzer.load_corrections(analyzer.DEFAULT_CORRECTIONS_FILE)
        )

    def test_correct_words_are_left_alone(self):
        for text in ("v Litovle a Litovli", "z Březové", "Olomouckou"):
            self.assertEqual(self.correct(text), text)

    def test_mistakes_are_fixed_without_chaining(self):
        self.assertEqual(self.correct("Litovl, Litovla"), "Litovel, Litovle")
        self.assertEqual(self.correct("řezové"), "Březové")
        self.assertEqual(self.correct("sto krum."), "sto korun.")


class TranscriptLoadingTests(unittest.TestCase):
    def _load(self, *lines):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transcript.txt"
            path.write_text(
                "\n\n".join(f"[0:00:{i:02d}] A:\n{t}" for i, t in enumerate(lines)),
                encoding="utf-8",
            )
            return analyzer.load_transcript(path)

    def test_hallucinations_and_repetition_loops_are_dropped(self):
        df = self._load(
            "Titulky vytvořil JohnyX.", "Hotel.", "Hotel.", "Hotel.", "Dál.", "Hotel."
        )
        self.assertEqual(list(df["text"]), ["Hotel.", "Dál.", "Hotel."])
        self.assertEqual(list(df["t"]), [1, 4, 5])

    def test_real_speech_about_subtitles_is_kept(self):
        text = "Ty titulky vytvořil náš kolega."
        self.assertEqual(list(self._load(text)["text"]), [text])


class TopicTests(unittest.TestCase):
    def test_topic_time_excludes_gaps_and_evidence_matches_inflected_words(self):
        sentence = "Do naší školy bude letos od září chodit mnohem více nových žáků."
        segments = pd.DataFrame(
            [
                {"t_start": s, "t_end": e, "speakers": ["A"], "speaker_texts": {"A": sentence}}
                for s, e in ((0, 300), (180, 480), (6000, 6300))
            ]
        )
        lemmatizer = analyzer.Lemmatizer(analyzer.MORPHODITA_MODEL)
        lemma_maps = [analyzer.Counter({"škola": 1})] * 3

        [topic] = analyzer.summarize_topics(segments, [0, 0, 0], lemma_maps, lemmatizer)

        self.assertEqual(topic["time_minutes"], 13.0)
        self.assertEqual(topic["time_range"], "0.0–8.0, 100.0–105.0 min")
        self.assertEqual(topic["representative_text"], [sentence])

    def test_unclustered_runs_become_topics(self):
        self.assertEqual(
            analyzer.label_unclustered_runs([-1, -1, 0, -1, 1, 1, -1]),
            [2, 2, 0, 3, 1, 1, 4],
        )
        self.assertEqual(analyzer.label_unclustered_runs([-1, -1]), [0, 0])

    def test_last_segment_ends_with_the_meeting(self):
        df = pd.DataFrame(
            [{"speaker": "A", "t_start": t, "t_end": t, "text": "x"} for t in (0, 350)]
        )
        with tempfile.TemporaryDirectory() as directory:
            segments = analyzer.build_segments(df, Path(directory))
        self.assertEqual(int(segments["t_end"].max()), 350)


class BriefTests(unittest.TestCase):
    def test_omitted_topics_and_real_duration_reach_the_article(self):
        topics = [_topic(1, 0, 20), _topic(2, 30, 10), _topic(3, 50, 1)]
        brief = analyzer.build_llm_query_payload(
            topics, max_topics=1, meeting_minutes=135.0
        )
        self.assertEqual(
            [t["keywords"] for t in brief["omitted_topics"]], [["slovo2"], ["slovo3"]]
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "llm_input.json"
            path.write_text(json.dumps(brief), encoding="utf-8")
            result = generator.generate_article(path, "2025-01-15", 23)
            prompt = Path(result["prompt_path"]).read_text(encoding="utf-8")

        self.assertEqual(result["metadata"]["meeting_duration"], "2 h 15 min")
        self.assertIn("slovo2", prompt)


if __name__ == "__main__":
    unittest.main()
