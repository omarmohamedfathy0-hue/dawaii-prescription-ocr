"""Structured item parsing, candidate retrieval and evaluation."""

import json
from collections import Counter
from difflib import SequenceMatcher


def normalize(value):
    return " ".join(value.casefold().split())


def parse_items(payload):
    """Reject damaged responses. Never guess missing fields or copy metadata."""
    if isinstance(payload, str):
        text = payload.strip()
        fence = chr(96) * 3
        if text.startswith(fence) and text.endswith(fence):
            text = text[3:-3].removeprefix("json").strip()
        payload = json.loads(text)
    if isinstance(payload, dict):
        payload = payload.get("items")
    if not isinstance(payload, list) or len(payload) > 100:
        raise ValueError("Expected a list of at most 100 items")
    lines = []
    for entry in payload:
        if isinstance(entry, dict):
            kind = entry.get("item_type", "medication")
            if kind == "unreadable":
                entry = "UNREADABLE"
            elif kind not in ("medication", "drug", "item"):
                raise ValueError("Unknown item type")
            else:
                entry = entry.get("raw_text")
        if not isinstance(entry, str) or not entry.strip() or len(entry) > 200:
            raise ValueError("Every item must contain a short, non-empty transcription")
        lines.append(entry.strip())
    return lines


def similarity(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def review(lines, catalog=()):
    """Keep transcription separate from suggestions, including ties."""
    result = []
    for line in lines:
        key = normalize(line)
        candidates = []
        if key and key != "unreadable":
            for label in dict.fromkeys(catalog):
                score = similarity(key, normalize(label))
                if score >= 0.65:
                    candidates.append({"label": label, "similarity": round(score, 4)})
        candidates.sort(key=lambda x: (-x["similarity"], x["label"]))
        result.append({"transcription": line, "candidates": candidates[:4], "needs_review": True})
    return result


def score_pair(reference, predicted, threshold=0.85):
    """Greedy one-to-one pairing within a document, excluding abstentions."""
    if not 0 < threshold <= 1:
        raise ValueError("Threshold must be in (0, 1]")
    ref = [normalize(x) for x in reference if normalize(x) != "unreadable"]
    hyp = [normalize(x) for x in predicted if normalize(x) != "unreadable"]
    pairs = sorted((-similarity(a, b), i, j)
                   for i, a in enumerate(ref) for j, b in enumerate(hyp))
    used_ref, used_hyp = set(), set()
    exact = 0
    for neg, i, j in pairs:
        if -neg < threshold:
            break
        if i not in used_ref and j not in used_hyp:
            used_ref.add(i)
            used_hyp.add(j)
            exact += int(ref[i] == hyp[j])
    count = len(used_ref)
    return Counter(reference=len(ref), predicted=len(hyp), exact=exact, matched=count,
                   missed=len(ref) - count, extra=len(hyp) - count,
                   reference_unreadable=len(reference) - len(ref),
                   predicted_unreadable=len(predicted) - len(hyp))


def demo():
    example = {"items": [{"raw_text": "Blue pncil"}, {"raw_text": "UNREADABLE"}]}
    lines = parse_items(example)
    print(json.dumps({"review": review(lines, ["Blue pencil", "White chalk"]),
                      "counts": score_pair(["Blue pencil", "White chalk"], lines)}, indent=2))


if __name__ == "__main__":
    demo()
