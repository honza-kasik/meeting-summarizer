"""
Extraction of motions read out at a meeting, together with their votes.

A motion is read out *before* the vote, so hearing "Zastupitelstvo města ...
schvaluje" does not mean it passed. The result is therefore taken only from the
vote that follows, and stays "nezjištěno" whenever the transcript is unclear.
"""

import re
from collections import Counter
from difflib import SequenceMatcher


ACCEPTED = "přijato"
REJECTED = "nepřijato"
UNKNOWN = "nezjištěno"

MAX_VOTE_DELAY = 150    # Seconds between the end of a motion and its vote
MAX_VOTE_LENGTH = 15    # Seconds over which one vote result is announced
MAX_MOTION_LENGTH = 90  # Seconds of text kept for one motion
VERB_DISTANCE = 160     # Characters within which a motion must name its action

# A resolution needs a majority of all council members, but the transcript only
# reveals how many voted. Requiring a clear margin over the largest vote seen at
# the meeting leaves room for absent members.
SAFE_MAJORITY = 0.6

# Includes common garbled forms: "mě stalitovel", "Zastupitelnost po města".
# The dative "zastupitelstvu" is left out, as it never opens a motion.
MOTION_RX = re.compile(
    r"\bzastupitel(?:stv[oa]\w*|nost\w*(?:\s+po)?)\s+m[ěe]\s?st\w*", re.IGNORECASE
)
REPORTED_SPEECH_RX = re.compile(r"\b(že|aby|kdy|kdyby|jestli)\s*$", re.IGNORECASE)
ACTION_RX = re.compile(
    r"\b(ne)?(schval(?!en)|bere\b|ukládá|pověřuj|souhlasí|volí\b|vydává|zamítá|"
    r"rozhodlo|rozhoduj|stanov|zřizuj|zrušuj|revokuj|deleguj|jmenuj|odvolává|"
    r"doporučuj|žádá)",
    re.IGNORECASE,
)
ITEM_RX = re.compile(r"\bv bod[ěi]\s+(\d+(?:\.\d+)?[a-d]?)\b", re.IGNORECASE)
PROCEDURAL_RX = re.compile(
    r"ověřovatel|zapisovatel|\bzápis|návrhov\w+ komis|program\w* (jednání|zasedání)|"
    r"kontrolu usnesení",
    re.IGNORECASE,
)
# Longer motions only mention such words in passing
MAX_PROCEDURAL_CHARS = 250
# Utterances that end the reading of a motion
END_OF_MOTION_RX = re.compile(
    r"\b(hlasování|hlasujte|hlasujme|nechat hlasovat)\b|^(tak\s+|dobře,?\s+)?děkuj[iu]\W*$",
    re.IGNORECASE,
)

NUMBER_WORDS = {
    "nula": 0, "jeden": 1, "jedna": 1, "dva": 2, "dvě": 2, "tři": 3, "čtyři": 4,
    "pět": 5, "šest": 6, "sedm": 7, "osm": 8, "osum": 8, "osům": 8, "devět": 9,
    "deset": 10, "jedenáct": 11, "dvanáct": 12, "třináct": 13, "čtrnáct": 14,
    "patnáct": 15, "šestnáct": 16, "sedmnáct": 17, "sednáct": 17,
    "osmnáct": 18, "devatenáct": 19, "dvacet": 20,
}
# Garbled numbers such as "16,1" must not be read as "1"
_NUM = r"(?<![\d.,])(?:\d{1,2}|(?<!\w)(?:" + "|".join(NUMBER_WORDS) + r"))(?!\w)"
_AFTER_FOR = (
    rf"(?=\s*(?:[,.!?]|$)|\s+(?:a|proti|jedno\w*|n[áa][vb]\w*|zdr\w*|nehlas\w*|děkuj\w*|{_NUM}))"
)
VOTE_RX = {
    "pro": (
        re.compile(rf"({_NUM})\.?\s+pro\b{_AFTER_FOR}", re.IGNORECASE),
        re.compile(rf"\bpro(?:\s?bylo)?\s+({_NUM})(?=\s*(?:[,.]|$)|\s+proti)", re.IGNORECASE),
    ),
    "proti": (
        re.compile(rf"({_NUM})\s+proti\b", re.IGNORECASE),
        re.compile(rf"\bproti\s+(?:jsou\s+|bylo\s+|byli\s+)?({_NUM})", re.IGNORECASE),
    ),
    "zdrželo_se": (
        re.compile(rf"\bz(?:drž|rež)\w*(?:\s+se)?\s+({_NUM})", re.IGNORECASE),
        re.compile(rf"({_NUM})\s+se\s+zdrž\w*", re.IGNORECASE),
    ),
    "nehlasovalo": (
        re.compile(rf"({_NUM})\s+nehlasoval\w*", re.IGNORECASE),
        re.compile(rf"\bnehlasoval\w*\s+({_NUM})", re.IGNORECASE),
    ),
}
REJECTED_RX = re.compile(r"\bneb(?:yl|ud)\w*\s+přijat", re.IGNORECASE)
ACCEPTED_RX = re.compile(
    r"\bb(?:yl|ud)\w*\s+(?:nakonec\s+)?přija[tl]|\bn[áa][vb]\w*\s+přijat|\bjsou\s+přijat",
    re.IGNORECASE,
)
UNANIMOUS_RX = re.compile(r"\bjednomysln", re.IGNORECASE)


def _to_number(token):
    return int(token) if token.isdigit() else NUMBER_WORDS[token.lower()]


def parse_votes(text):
    """Return the vote counts announced in text, e.g. {"pro": 17, "proti": 0}."""
    votes = {}
    for name, patterns in VOTE_RX.items():
        for pattern in patterns:
            found = pattern.findall(text)
            if found:
                # Speakers correct themselves, so the last number counts
                votes[name] = _to_number(found[-1])
                break
    return votes


def _announces_vote(text):
    votes = parse_votes(text)
    return (
        bool(votes.keys() - {"proti"})
        or bool(REJECTED_RX.search(text) or ACCEPTED_RX.search(text))
        or bool(UNANIMOUS_RX.search(text))
    )


def _find_votes(rows):
    """Group consecutive result announcements into votes."""
    found = []
    i = 0
    while i < len(rows):
        if not _announces_vote(rows[i]["text"]):
            i += 1
            continue
        first = i
        text = rows[i]["text"]
        while (
            i + 1 < len(rows)
            and rows[i + 1]["t"] - rows[first]["t"] <= MAX_VOTE_LENGTH
            and not MOTION_RX.search(rows[i + 1]["text"])
            and not ("pro" in parse_votes(rows[i + 1]["text"]) and "pro" in parse_votes(text))
        ):
            i += 1
            # The period keeps "zdrželo se 9" + "proti jsou 3" apart
            text += ". " + rows[i]["text"]
        found.append({"row": first, "last_row": i, "t": rows[first]["t"], "text": text,
                      "votes": parse_votes(text)})
        i += 1
    return found


def decide_result(text, votes, largest_vote):
    """Decide whether a motion passed; UNKNOWN unless it is clear."""
    in_favour = votes.get("pro")
    counted = sum(votes.values())
    lost_count = in_favour is not None and counted > in_favour and in_favour * 2 <= counted
    if REJECTED_RX.search(text):
        return REJECTED
    if ACCEPTED_RX.search(text) or UNANIMOUS_RX.search(text):
        return UNKNOWN if lost_count else ACCEPTED
    if lost_count:
        return REJECTED
    if in_favour is not None and in_favour >= SAFE_MAJORITY * largest_vote:
        return ACCEPTED
    return UNKNOWN


def _starts_motion(rows, i):
    match = MOTION_RX.search(rows[i]["text"])
    if not match or REPORTED_SPEECH_RX.search(rows[i]["text"][:match.start()]):
        return None
    following = " ".join(row["text"] for row in rows[i:i + 3])
    if not ACTION_RX.search(following[match.start():match.start() + VERB_DISTANCE]):
        return None
    return match.start()


def _readers(rows, i):
    """
    Speakers whose utterances may belong to the motion starting at row i.

    Diarization often assigns the opening words to someone else, so the main
    speaker of the following seconds counts as a reader too, unless the opening
    utterance is already a complete motion.
    """
    text = rows[i]["text"]
    if ACTION_RX.search(text) and text.rstrip().endswith((".", "!", "?")):
        return {rows[i]["speaker"], "UNKNOWN"}
    following = Counter(
        row["speaker"] for row in rows[i + 1:i + 8] if row["t"] - rows[i]["t"] <= 15
    )
    return {rows[i]["speaker"], "UNKNOWN"} | {s for s, _ in following.most_common(1)}


def _drop_repeated_readings(motions):
    """Keep only the last reading when a motion is read again right away."""
    kept = []
    for motion in motions:
        previous = kept[-1] if kept else None
        if (
            previous
            and not previous["votes"]
            and previous["result"] == UNKNOWN
            and motion["t"] - previous["t"] <= MAX_VOTE_DELAY
            and SequenceMatcher(None, previous["text"], motion["text"]).ratio() >= 0.7
        ):
            kept.pop()
        kept.append(motion)
    return kept


def extract_motions(rows):
    """
    Find motions and their votes in a transcript.

    Args:
        rows: Utterances in time order, dicts with t (seconds), speaker and text

    Returns:
        tuple: (motions, unmatched_votes)
            - motions: dicts with t, item, text, procedural, votes and result
            - unmatched_votes: votes that follow no motion closely enough
    """
    votes = _find_votes(rows)
    vote_by_row = {vote["row"]: vote for vote in votes}
    largest_vote = max((sum(vote["votes"].values()) for vote in votes), default=0)
    starts = {}
    for i in range(len(rows)):
        offset = _starts_motion(rows, i)
        if offset is not None:
            starts[i] = offset

    motions = []
    matched = set()
    for i, offset in starts.items():
        parts = [rows[i]["text"][offset:]]
        end = i
        readers = _readers(rows, i)
        for j in range(i + 1, len(rows)):
            if (
                j in starts
                or j in vote_by_row
                or rows[j]["speaker"] not in readers
                or rows[j]["t"] - rows[i]["t"] > MAX_MOTION_LENGTH
                or END_OF_MOTION_RX.search(rows[j]["text"])
            ):
                break
            parts.append(rows[j]["text"])
            end = j
        text = " ".join(parts)
        if not ACTION_RX.search(text):
            continue  # a false start: only "Zastupitelstvo města ..." was said

        vote = None
        for j in range(i, len(rows)):
            if j > i and j in starts or rows[j]["t"] - rows[end]["t"] > MAX_VOTE_DELAY:
                break
            if j in vote_by_row:
                vote = vote_by_row[j]
                matched.add(j)
                break

        item = ITEM_RX.search(text)
        motions.append({
            "t": rows[i]["t"],
            "item": item.group(1) if item else None,
            "text": text,
            "procedural": (
                len(text) <= MAX_PROCEDURAL_CHARS and bool(PROCEDURAL_RX.search(text))
            ),
            "votes": vote["votes"] if vote else {},
            "result": decide_result(vote["text"], vote["votes"], largest_vote) if vote else UNKNOWN,
        })

    unmatched = [
        {
            "t": vote["t"],
            "votes": vote["votes"],
            "result": decide_result(vote["text"], vote["votes"], largest_vote),
        }
        for vote in votes
        if vote["row"] not in matched and vote["votes"]
    ]
    return _drop_repeated_readings(motions), unmatched
