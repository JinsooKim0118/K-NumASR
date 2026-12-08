"""K-ITN regression tests. Run: python tests/test_itn.py (or pytest).

K-ITN may only change how a number is written, never its value. Besides the unit cases below,
test_value_preserved re-checks every prediction in predictions/: K-ITN must never lose a gold
number that the hypothesis already had right (items_ok of Value-NEM may not drop). It may still
turn a misheard word into a digit (환불은 heard as 한 번은 -> 1번은); that is not a value change.
Add a case here for every rule you add or bug you fix.
"""
import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from knumasr.itn import korean_itn
from knumasr.value_match import gold_from_text, match_items

# (input, expected K-ITN output)
CASES = [
    # conversions K-ITN is for
    ("결제하실 금액은 6,700만 원입니다.", "결제하실 금액은 67000000원입니다."),
    ("3만 5천원", "35000원"),
    ("삼만 오천 원", "35000원"),
    ("18억 8천만 원", "1880000000원"),
    ("육천 칠백 만 원", "67000000원"),
    ("2만 6천 100원", "26100원"),
    ("35만원", "350000원"),
    ("33만 명", "330000명"),
    ("35,000원", "35000원"),
    ("스물세 살", "23살"),
    ("열다섯 개", "15개"),
    ("스무 개", "20개"),
    ("공일공 일이삼사 오육칠팔", "010 1234 5678"),
    ("이천이십오 년 시월", "2025년 10월"),
    ("오후 네 시 십오 분", "오후 4시 15분"),
    # fixed: 만 starting a word after a phone number is not the unit 만
    ("수빈 씨 번호가 010-9787-5347 만나요.", "수빈 씨 번호가 010-9787-5347 만나요."),
    ("010 588 13998 만나요.", "010 588 13998 만나요."),
    # fixed: Arabic digits before a counter keep their leading zero
    ("현우 씨 번호가 051948214일 맞나요?", "현우 씨 번호가 051948214일 맞나요?"),
    # fixed: native numerals written with a space between tens and ones
    ("의자 열 다섯 개를", "의자 15개를"),
    ("손님 마흔 세 명", "손님 43명"),
    ("학생 마흔 한 명이", "학생 41명이"),
    # fixed: a native numeral right after a digit is not a separate number
    ("스페이 사람들인 3세 개 동안", "스페이 사람들인 3세 개 동안"),
    # words that look like numbers stay as they are
    ("2시간 만에", "2시간 만에"),
    ("4년 만에", "4년 만에"),
    ("이 분이", "이 분이"),
    ("그 분", "그 분"),
]


def test_cases():
    bad = [(i, e, korean_itn(i)) for i, e in CASES if korean_itn(i) != e]
    assert not bad, "\n".join(f"{i!r}: expected {e!r} got {g!r}" for i, e, g in bad)


# Reviewed exceptions: the hypothesis itself reads two ways, and K-ITN's reading is a valid one.
ACCEPTED = {
    # 정답 "41 투구만에": 사십 일 두그 만에 -> 40일 (사십 일 = 41 or 40 days)
    ("wav2vec2-xlsr-ko.jsonl", "fleurs_dev_1609_0017"),
    ("wav2vec2-xlsr-ko.jsonl", "fleurs_dev_1609_0018"),
    # 정답 "루이 16세, 마리": 십 육 세 마리 -> 십 육 3마리 (세 마리 = three animals). Blocking 세 after a
    # Hangul number would also block 학생이 세 명.
    ("wav2vec2-xlsr-ko.jsonl", "fleurs_dev_1637_0016"),
}


def _gold():
    gold = {}
    for p in glob.glob(os.path.join(ROOT, "data", "*", "numbers.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    g = json.loads(line)
                    gold[g["id"]] = g
    return gold


def value_regressions():
    """Utterances where K-ITN loses a gold number the hypothesis had right."""
    gold, out = _gold(), []
    for p in sorted(glob.glob(os.path.join(ROOT, "predictions", "*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                g = gold.get(r["id"])
                items = g["items"] if g and g["text"] == r["ref"] else gold_from_text(r["ref"], r["category"])
                after = korean_itn(r["hyp"])
                if (os.path.basename(p), r["id"]) in ACCEPTED:
                    continue
                if match_items(after, items)["items_ok"] < match_items(r["hyp"], items)["items_ok"]:
                    out.append((os.path.basename(p), r["id"], r["hyp"], after))
    return out


def test_value_preserved():
    bad = value_regressions()
    assert not bad, "\n".join(f"{s} {i}: {h!r} -> {a!r}" for s, i, h, a in bad)


if __name__ == "__main__":
    test_cases()
    bad = value_regressions()
    for s, i, h, a in bad:
        print(f"VALUE CHANGED {s} {i}: {h!r} -> {a!r}")
    assert not bad, f"{len(bad)} utterances lost their value after K-ITN"
    print(f"ok: {len(CASES)} cases, no value regressions")
