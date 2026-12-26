import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix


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
                {"t_start": s, "t_end": e, "speakers": ["A"], "speaker_texts": {"A": sentence},
                 "speaker_parts": {"A": [(s + 7, sentence)]}}
                for s, e in ((0, 300), (180, 480), (6000, 6300))
            ]
        )
        lemmatizer = analyzer.Lemmatizer(analyzer.MORPHODITA_MODEL)
        X = csr_matrix([[1.0]] * 3)

        [topic] = analyzer.summarize_topics(segments, [0, 0, 0], X, ["škola"], lemmatizer)

        self.assertEqual(topic["time_minutes"], 13.0)
        self.assertEqual(topic["time_range"], "0.0–8.0, 100.0–105.0 min")
        self.assertEqual(topic["representative_text"], [sentence])
        self.assertEqual(topic["representative_evidence"][0]["time"], "0:00:07")

    def test_keywords_prefer_characteristic_words(self):
        X = csr_matrix([[0.2, 0.9, 0.5], [0.2, 0.0, 0.1]])
        names = ["město", "lom", "pan"]
        self.assertEqual(analyzer._compute_top_lemmas([0], X, names), ["lom", "město"])

    def test_sentences_get_the_time_they_begin(self):
        parts = [(10, "První věta. Druhá"), (14, "věta končí."), (20, "Třetí 3.5 věta")]
        self.assertEqual(
            analyzer._timed_sentences(parts),
            [(10, "První věta."), (10, "Druhá věta končí."), (20, "Třetí 3.5 věta")],
        )

    def test_unclustered_runs_become_topics(self):
        self.assertEqual(
            analyzer.label_unclustered_runs([-1, -1, 0, -1, 1, 1, -1]),
            [2, 2, 0, 3, 1, 1, 4],
        )
        self.assertEqual(analyzer.label_unclustered_runs([-1, -1]), [0, 0])

    def test_last_segment_ends_with_the_meeting(self):
        df = pd.DataFrame(
            [{"speaker": "A", "t_start": t, "t_end": t, "text": "x", "parts": [(t, "x")]}
             for t in (0, 350)]
        )
        with tempfile.TemporaryDirectory() as directory:
            segments = analyzer.build_segments(df, Path(directory))
        self.assertEqual(int(segments["t_end"].max()), 350)


class BriefTests(unittest.TestCase):
    def test_video_links_reach_the_brief_but_not_the_prompt(self):
        motion = {"t": 83, "item": "1", "text": "Schvaluje.", "procedural": False,
                  "votes": {}, "result": "nezjištěno"}
        brief = analyzer.build_llm_query_payload([_topic(1, 0, 20)], motions=[motion])
        analyzer.add_video_links(brief, "https://www.youtube.com/watch?v=abc&t=5s")

        self.assertEqual(
            brief["motions"][0]["video_url"], "https://www.youtube.com/watch?v=abc&t=83s"
        )
        prompt = generator.build_llm_prompt(generator.prepare_topics_for_llm(brief))
        self.assertIn('"time": "0:01:23"', prompt)
        self.assertNotIn("youtube", prompt)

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
