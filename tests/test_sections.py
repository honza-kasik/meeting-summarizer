from motions import ACCEPTED, REJECTED, extract_motions
from sections import build_sections, sections_to_json, sections_to_markdown


def _sections(*lines):
    rows = [{"t": t, "speaker": speaker, "text": text} for t, speaker, text in lines]
    motions, _ = extract_motions(rows)
    sections = build_sections(rows, motions)
    # Whatever the division, no speech may be lost or repeated
    assert " ".join(p["text"] for s in sections for p in s["passage"]) == " ".join(
        row["text"] for row in rows
    )
    assert sum(len(s["motions"]) for s in sections) == len(motions)
    return sections


def _starts(sections):
    return [section["start"] for section in sections]


def test_section_ends_with_its_vote():
    first, second, rest = _sections(
        (0, "A", "Bod 5.1 je smlouva."),
        (20, "B", "Zastupitelstvo města Litovel schvaluje smlouvu."),
        (30, "A", "19 pro. Další bod je 6.4, prodej pozemku."),
        (40, "C", "Já jsem proti prodeji."),
        (200, "A", "4 pro, 15 proti."),
        (210, "A", "A teď různé."),
    )
    assert (first["item"], first["votes"][0]["result"]) == ("5.1", ACCEPTED)
    assert (second["item"], second["votes"][0]["result"]) == ("6.4", REJECTED)
    assert second["introduction"].startswith("bod je 6.4, prodej")
    assert "proti prodeji" in second["passage"][0]["text"]
    assert rest["votes"] == []


def test_votes_on_variants_stay_in_one_section():
    [section] = _sections(
        (0, "A", "Bod 6.6 je prodej pozemku."),
        (60, "A", "Pro 5, proti 3, zdrželo se 10. Poprosím o variantu B."),
        (75, "B", "Zastupitelstvo města Litovel v bodě 6.6 schvaluje prodej 315 metrů."),
        (100, "A", "Pro 4, proti 4, zdrželo se 11."),
    )
    assert [vote["votes"]["pro"] for vote in section["votes"]] == [5, 4]


def test_quick_votes_on_different_items_are_divided():
    assert _starts(_sections(
        (0, "A", "Bod 9.2."),
        (10, "A", "18 pro. Máme tady další bod, směnu."),
        (20, "B", "Bez dotazů."),
        (50, "A", "17 pro."),
    )) == [0, 20]


def test_debate_after_the_vote_stays_with_its_item():
    sections = _sections(
        (0, "A", "Bod 7.2 jsou povodně."),
        (100, "A", "19 pro."),
        (110, "A", "Jenom doplním, že se opravuje jez."),
        (400, "A", "Další bod je 7.3, školy."),
        (600, "A", "19 pro."),
    )
    assert _starts(sections) == [0, 400]
    assert [section["item"] for section in sections] == ["7.2", "7.3"]


def test_announcement_after_a_vote_does_not_take_the_previous_debate():
    sections = _sections(
        (0, "A", "17 pro."),
        (5, "B", "Navrhuji zprávu o odpočívce."),
        (300, "A", "19 pro. Další bod 7.1 je soudní spor."),
        (310, "A", "Máte dotazy?"),
        (500, "A", "18 pro."),
    )
    assert _starts(sections) == [0, 5, 310]
    assert [section["item"] for section in sections] == [None, None, "7.1"]


def test_remark_about_an_older_decision_is_no_boundary():
    assert len(_sections(
        (0, "A", "Bod 6.8 je územní plán."),
        (300, "B", "Loni ten návrh byl přijat a nic se nestalo."),
        (600, "A", "17 pro."),
    )) == 1


def test_garbled_item_numbers():
    for text, item in [("Bot 6, 4, pozemek.", "6.4"), ("bod 9 4 smlouva", "9.4"),
                       ("bodům a to je 6.7. Smlouva", "6.7"), ("bod 66, žádost", None)]:
        assert _sections((0, "A", text), (60, "A", "19 pro."))[0]["item"] == item


def test_break_is_not_counted_as_debate():
    [section] = _sections((0, "A", "Vyhlašuji přestávku."), (600, "A", "Pokračujeme."))
    assert section["spoken_seconds"] == 30


def test_outputs():
    sections = _sections((0, "A", "Bod 5.1 | smlouva."), (65, "A", "18 pro, 1 nehlasoval."))
    [entry] = sections_to_json(sections, lambda seconds: f"https://v/?t={seconds}")
    assert entry["votes"] == [
        {"time": "0:01:05", "votes": {"pro": 18, "nehlasovalo": 1}, "result": ACCEPTED}
    ]
    assert entry["video_link"] == "https://v/?t=0"
    text = sections_to_markdown(sections)
    assert "přijato (pro 18, nehlasovalo 1)" in text
    assert "5.1 \\| smlouva" in text


def test_empty_transcript():
    assert build_sections([], []) == []
