"""
Division of a meeting into sections, one for each voted item.

The debate on an item is roughly everything said between the previous vote and
its own vote. Unlike topics, sections keep the complete passage of the
transcript, in order, together with its motions and votes.
"""

import re
from datetime import timedelta

from motions import (
    MAX_MOTION_LENGTH,
    MAX_VOTE_DELAY,
    MAX_VOTE_LENGTH,
    MOTION_RX,
    _announces_vote,
    _find_votes,
    decide_result,
    parse_votes,
)


# Votes this close together (seconds) concern one item, unless a new one was announced
MAX_SERIES_GAP = 120
# A longer silence (seconds), e.g. a break, does not count as debate
MAX_COUNTED_GAP = 30
# Seconds from the start of a section in which its item is announced
ANNOUNCEMENT_WINDOW = 90
MAX_INTRODUCTION_CHARS = 200

# "6.8", also transcribed as "6, 8", "6 8" or "6-8"
_SUBITEM_NUMBER = r"\d{1,2}(?:\s?[.,-]\s?|\s)\d{1,2}"
# "bot" is a common garbled form of "bod"
_ITEM_WORD = r"\bbo[dt](?:u|y|em|ům)?\s+(?:a\s+to\s+)?(?:je\s+)?(?:číslo\s+)?"
NUMBERED_ITEM_RX = re.compile(
    rf"{_ITEM_WORD}({_SUBITEM_NUMBER}|1?\d)(?![\d%])", re.IGNORECASE
)
# Clear enough to move on to a new item even long after the previous vote
NEXT_ITEM_RX = re.compile(rf"\bdalší\w*\s+{_ITEM_WORD}{_SUBITEM_NUMBER}(?!\d)", re.IGNORECASE)
NEW_ITEM_RX = re.compile(
    rf"{NUMBERED_ITEM_RX.pattern}|\b(?:další\w*|poslední\w*)\s+bo[dt]|"
    r"\bmáme\s+(?:tady|tu|před)\b|\bpokračuj|\bjedeme\s+d|"
    r"(?<![\d.,])\d{1,2}[.,]\d{1,2}\s+(?:jedná|je|jsou)\b",
    re.IGNORECASE,
)


def _boundary_votes(rows, motions):
    """
    Votes that end a debate.

    "Návrh byl přijat" without any count may only be a remark about the past,
    so it needs a motion shortly before it or a new item right after it.
    """
    votes = []
    for vote in _find_votes(rows):
        since = max(
            vote["t"] - MAX_MOTION_LENGTH - MAX_VOTE_DELAY,
            votes[-1]["t"] if votes else 0,
        )
        after = " ".join(
            row["text"] for row in rows[vote["row"]:vote["row"] + 20]
            if row["t"] - vote["t"] <= MAX_VOTE_LENGTH
        )
        if (
            vote["votes"]
            or any(since <= motion["t"] <= vote["t"] for motion in motions)
            or NEW_ITEM_RX.search(after)
        ):
            votes.append(vote)
    return votes


def _row_after(rows, vote):
    """First row after the result; the chair often goes on to the next item at once."""
    i = vote["row"] + 1
    while i <= vote["last_row"] and (
        parse_votes(rows[i]["text"]) or _announces_vote(rows[i]["text"])
    ):
        i += 1
    return i


def _continues_item(rows, previous, vote):
    """Whether a vote belongs to the same item as the previous one."""
    if vote["t"] - previous["t"] > MAX_SERIES_GAP:
        return False
    # The announcement may share an utterance with the result, but not with a motion
    for row in rows[previous["row"]:vote["row"]]:
        motion = MOTION_RX.search(row["text"])
        if NEW_ITEM_RX.search(row["text"][:motion.start()] if motion else row["text"]):
            return False
        if motion:
            break
    return True


def _spoken_seconds(rows, end):
    times = [row["t"] for row in rows] + [end]
    return sum(min(b - a, MAX_COUNTED_GAP) for a, b in zip(times, times[1:]))


def _late_announcement(rows, first, start, end):
    """
    Row in which the next item is announced after further debate on the previous one.

    Returns start when the item is announced right away or never clearly.
    """
    for i in range(first, end):
        text = rows[i]["text"]
        if rows[i]["t"] - rows[start]["t"] <= ANNOUNCEMENT_WINDOW:
            if NUMBERED_ITEM_RX.search(text):
                return start
        elif NEXT_ITEM_RX.search(text):
            return i
    return start


def _introduction(rows, first, start, end):
    """Return the announced item number and the words introducing the item."""
    window = [
        row["text"] for row in rows[first:end]
        if row["t"] - rows[start]["t"] <= ANNOUNCEMENT_WINDOW
    ]
    text = " ".join(window)
    numbered = NUMBERED_ITEM_RX.search(text)
    announced = numbered or NEW_ITEM_RX.search(text)
    item = ".".join(re.findall(r"\d+", numbered.group(1))) if numbered else None
    text = text[announced.start():] if announced else " ".join(
        row["text"] for row in rows[start:min(start + 10, end)]
    )
    if len(text) > MAX_INTRODUCTION_CHARS:
        text = text[:MAX_INTRODUCTION_CHARS].rsplit(" ", 1)[0] + "…"
    return item, text


def _merge_passage(rows):
    """Join consecutive utterances of one speaker into paragraphs."""
    passage = []
    for row in rows:
        if passage and passage[-1]["speaker"] == row["speaker"]:
            passage[-1]["text"] += " " + row["text"]
        else:
            passage.append({"t": row["t"], "speaker": row["speaker"], "text": row["text"]})
    return passage


def build_sections(rows, motions):
    """
    Divide a meeting into sections that end with a vote.

    Args:
        rows: Utterances in time order, dicts with t (seconds), speaker and text
        motions: Motions from extract_motions() for the same rows

    Returns:
        list: Sections in time order that together cover every utterance. Each has
            start, end, spoken_seconds, item, introduction, motions, votes and
            passage. The part after the last vote has no votes.
    """
    if not rows:
        return []
    votes = _boundary_votes(rows, motions)
    largest_vote = max((sum(vote["votes"].values()) for vote in votes), default=0)

    series = []
    for vote in votes:
        if series and _continues_item(rows, series[-1][-1], vote):
            series[-1].append(vote)
        else:
            series.append([vote])

    # [first row to search for the announcement, start, end, votes]
    bounds = []
    first = start = 0
    for group in series + [[]]:
        end = _row_after(rows, group[-1]) if group else len(rows)
        if start == end:
            break
        if bounds:
            # The row with the result may announce the item after this one
            announced = _late_announcement(rows, first, start, group[0]["row"] if group else end)
            if announced != start:
                bounds[-1][2] = first = start = announced
        bounds.append([first, start, end, group])
        if group:
            first, start = group[-1]["row"], end

    sections = []
    for first, start, end, group in bounds:
        start_t = rows[start]["t"]
        end_t = rows[end]["t"] if end < len(rows) else rows[-1]["t"]
        is_last = end == len(rows)
        own_motions = [
            motion for motion in motions
            if start_t <= motion["t"] and (is_last or motion["t"] < end_t)
        ]
        item, introduction = _introduction(
            rows, first, start, max(group[-1]["row"], start + 1) if group else end
        )
        sections.append({
            "start": start_t,
            "end": end_t,
            "spoken_seconds": _spoken_seconds(rows[start:end], end_t),
            # The motion is read from the screen, so its number is more reliable
            "item": next((m["item"] for m in own_motions if m["item"]), item),
            "introduction": introduction,
            "motions": own_motions,
            "votes": [
                {
                    "t": vote["t"],
                    "votes": vote["votes"],
                    "result": decide_result(vote["text"], vote["votes"], largest_vote),
                }
                for vote in group
            ],
            "passage": _merge_passage(rows[start:end]),
        })
    return sections


def _timestamp(seconds):
    return str(timedelta(seconds=int(seconds)))


def _format_votes(vote):
    counts = ", ".join(f"{name.replace('_', ' ')} {n}" for name, n in vote["votes"].items())
    return f"{vote['result']} ({counts})" if counts else vote["result"]


def sections_to_json(sections, link=None):
    """
    Return sections with readable times for sections.json.

    Args:
        sections: Sections from build_sections()
        link: Optional function that turns seconds into a link to the video
    """
    def timed(item, **extra):
        result = {"time": _timestamp(item["t"]), **extra}
        result.update((key, value) for key, value in item.items() if key != "t")
        return result

    result = []
    for number, section in enumerate(sections, 1):
        entry = {
            "section": number,
            "start": _timestamp(section["start"]),
            "end": _timestamp(section["end"]),
            "minutes": round(section["spoken_seconds"] / 60, 1),
            "item": section["item"],
            "introduction": section["introduction"],
            "motions": [timed(motion) for motion in section["motions"]],
            "votes": [timed(vote) for vote in section["votes"]],
            "passage": [timed(part) for part in section["passage"]],
        }
        if link:
            entry["video_link"] = link(section["start"])
        result.append(entry)
    return result


def sections_to_markdown(sections, link=None):
    """Return an overview table followed by the complete passage of each section."""
    lines = [
        "# Jednání po bodech", "",
        "| # | Začátek | Minut | Bod | Hlasování | Úvod |",
        "|---|---|---|---|---|---|",
    ]
    details = []
    for number, section in enumerate(sections, 1):
        start = _timestamp(section["start"])
        if link:
            start = f"[{start}]({link(section['start'])})"
        minutes = f"{section['spoken_seconds'] / 60:.1f}"
        votes = "; ".join(_format_votes(vote) for vote in section["votes"]) or "bez hlasování"
        introduction = section["introduction"].replace("|", "\\|")
        lines.append(
            f"| {number} | {start} | {minutes} | {section['item'] or '?'} | {votes} | {introduction} |"
        )
        details += [
            "", f"## {number}. Bod {section['item'] or '?'}", "",
            f"{start}–{_timestamp(section['end'])}, {minutes} min", "",
        ]
        details += [
            f"- **Hlasování {_timestamp(vote['t'])}:** {_format_votes(vote)}"
            for vote in section["votes"]
        ]
        for part in section["passage"]:
            details += ["", f"**[{_timestamp(part['t'])}] {part['speaker']}:** {part['text']}"]
    return "\n".join(lines + details) + "\n"
