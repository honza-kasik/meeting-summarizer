import pytest

from motions import ACCEPTED, REJECTED, UNKNOWN, extract_motions, parse_votes


def _rows(*lines):
    return [{"t": t, "speaker": speaker, "text": text} for t, speaker, text in lines]


# An unrelated vote that shows how many members the council has
FULL_VOTE = [(0, "A", "19 pro.")]


@pytest.mark.parametrize("text, votes", [
    ("19. pro. Děkuji.", {"pro": 19}),
    ("17 pro, proti 0, zdrželi se 2.", {"pro": 17, "proti": 0, "zdrželo_se": 2}),
    ("Pro 5, proti 3, zdrželo se 10.", {"pro": 5, "proti": 3, "zdrželo_se": 10}),
    ("Čtyři pro, dva proti, zdrželo se dvanáct, nehlasoval jeden.",
     {"pro": 4, "proti": 2, "zdrželo_se": 12, "nehlasovalo": 1}),
    ("19. Pro nábradu bude přijat.", {"pro": 19}),
    ("Takže 17, 18 pro, zdržel se 1", {"pro": 18, "zdrželo_se": 1}),
    ("16,1 pro, takže nábr přijat.", {}),
    ("A bylo tam 88 lidí pro nás.", {}),
    ("To je pro 40 lidí.", {}),
])
def test_parse_votes(text, votes):
    assert parse_votes(text) == votes


@pytest.mark.parametrize("announcement, result", [
    ("18 pro, 1 nehlasoval.", ACCEPTED),
    ("Čtyři pro, dva proti, zdrželo se dvanáct.", REJECTED),
    ("Návrh nebyl přijat.", REJECTED),
    ("16,1 pro, takže nábr přijat.", ACCEPTED),
    ("10 pro.", UNKNOWN),
    ("4 pro, 9 proti, návrh byl přijat.", UNKNOWN),
])
def test_result_comes_from_the_vote(announcement, result):
    [motion], _ = extract_motions(_rows(
        *FULL_VOTE,
        (100, "B", "Zastupitelstvo města Litovel v bodě 6.6. po projednání schvaluje"),
        (104, "B", "prodej pozemku."),
        (130, "A", announcement),
    ))
    assert motion["item"] == "6.6"
    assert motion["text"].endswith("prodej pozemku.")
    assert motion["result"] == result


def test_motion_without_vote_is_unknown():
    [motion], _ = extract_motions(_rows(
        *FULL_VOTE,
        (100, "B", "Zastupitelstvo města Litovel schvaluje prodej."),
        (105, "C", "Já s tím nesouhlasím."),
    ))
    assert motion["result"] == UNKNOWN
    assert "nesouhlasím" not in motion["text"]


def test_late_vote_is_not_assigned_to_a_motion():
    [motion], unmatched = extract_motions(_rows(
        (100, "B", "Zastupitelstvo města Litovel schvaluje prodej."),
        (800, "A", "Pro tři, proti devět, zdrželo se sedm."),
    ))
    assert motion["result"] == UNKNOWN
    assert [vote["result"] for vote in unmatched] == [REJECTED]


def test_vote_belongs_to_the_nearest_motion():
    motions, _ = extract_motions(_rows(
        (100, "B", "Zastupitelstvo města Litovel schvaluje prodej pozemku."),
        (120, "B", "Zastupitelstvo města Litovel ukládá starostovi podepsat smlouvu."),
        (130, "A", "19 pro."),
    ))
    assert [motion["result"] for motion in motions] == [UNKNOWN, ACCEPTED]


def test_repeated_reading_is_kept_once():
    motions, _ = extract_motions(_rows(
        (100, "B", "Zastupitelstvo města Litovel bere na vědomí kontrolu usnesení."),
        (110, "C", "Zastupitelstvo města Litovel bere na vědomí kontrolu usnesení."),
        (120, "A", "19 pro."),
    ))
    assert [(m["t"], m["result"]) for m in motions] == [(110, ACCEPTED)]


def test_votes_split_across_utterances_and_wrong_first_speaker():
    [motion], _ = extract_motions(_rows(
        (100, "A", "Zastupitelstvo města Litovle"),
        (102, "B", "po projednání schvaluje doplnění"),
        (104, "B", "programu jednání."),
        (120, "UNKNOWN", "Dobře, zdrželo se 9"),
        (122, "A", "proti jsou 3."),
        (124, "A", "Nehlasoval 1, probylo 5."),
    ))
    assert motion["text"].endswith("programu jednání.")
    assert motion["procedural"]
    assert motion["votes"] == {"pro": 5, "proti": 3, "zdrželo_se": 9, "nehlasovalo": 1}
    assert motion["result"] == REJECTED


@pytest.mark.parametrize("text", [
    "Mně vadí, že zastupitelstvo města schvaluje takové věci.",
    "Předloží se zastupitelstvu města Litovle, schvaluje se to potom.",
    "Začíná zastupitelstvo města Litovel.",
])
def test_talking_about_the_council_is_not_a_motion(text):
    assert extract_motions(_rows((0, "A", text)))[0] == []


def test_long_motion_mentioning_a_record_is_not_procedural():
    [motion], _ = extract_motions(_rows((
        0, "A",
        "Zastupitelstvo města Litovel schvaluje založení obchodní společnosti "
        + "s ručením omezeným " * 12 + "a její zápis do rejstříku.",
    )))
    assert not motion["procedural"]


def test_false_start_is_dropped():
    motions, _ = extract_motions(_rows(
        (0, "A", "Zastupitelstvo města Litovel."),
        (2, "A", "Zastupitelstvo města Litovel schvaluje prodej."),
    ))
    assert [motion["t"] for motion in motions] == [2]
