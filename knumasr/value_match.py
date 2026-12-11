"""Value-level numeric matching (Value-NEM).

The gold side is a list of numeric items per utterance, e.g.
    [{"t": "num", "v": "67000000"}]               amount, count, year, ...
    [{"t": "digits", "v": "01058813998"}]          phone / account numbers
    [{"t": "num", "v": "5", "opt": true}]          number written in Hangul in the reference

Instead of parsing the hypothesis with an ITN (which would make the evaluator depend on
the method being evaluated), every gold value is expanded into a regular expression that
accepts all valid Korean surface forms of that value: 67,000,000 / 67000000 / 6,700만 /
6700만 / 6천7백만 / 육천칠백만 / ... The hypothesis is correct when every required item is
found, in order, and no extra Arabic number is left over.
"""
import re
import unicodedata
from functools import lru_cache

from .korean_numbers import NATIVE_ONES_ATTR, NATIVE_TENS

SINO = ["영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
DIGIT_READ = {0: "공|영", 1: "일", 2: "이", 3: "삼", 4: "사", 5: "오", 6: "육|륙", 7: "칠", 8: "팔", 9: "구"}
BIG = [(10**12, "조"), (10**8, "억"), (10**4, "만")]
BIG_VALUE = {u: v for v, u in BIG}
SMALL = [(1000, "천"), (100, "백"), (10, "십")]
UNIT_CHARS = "십백천만억조"
HANGUL_DIGITS = "영공일이삼사오육륙칠팔구"
NATIVE_CARDINAL = {"한": "하나", "두": "둘", "세": "셋", "네": "넷", "스무": "스물"}

# A Hangul-only number of one or two syllables (이, 오, 세, 백팔, 다섯, ...) is easily confused with
# ordinary words, so it only counts when a counter or unit follows it.
COUNTERS = [
    "번째", "번", "명", "개", "살", "세기", "세트", "세", "년", "월", "일", "시간", "시", "분", "초", "원", "위", "점",
    "차", "대", "주", "가지", "마리", "척", "장", "런", "피트", "마일", "미터", "인치", "킬로미터", "킬로그램", "킬로",
    "센티미터", "센티", "밀리미터", "밀리", "퍼센트", "프로", "달러", "파운드", "득점", "투구", "접시", "도", "층", "호",
    "회", "권", "잔", "줄", "병", "곳", "달", "켤레", "인분", "주년", "연승", "사람", "살이",
    "부터", "에서",  # ranges: 일부터 세 마리, 십 분에서 육십 분
]
_COUNTER_AFTER = re.compile(r"\s*(?:" + "|".join(map(re.escape, sorted(set(COUNTERS), key=len, reverse=True))) + r"|[A-Za-z%])")


def _digit_alt(d):
    return f"(?:{d}|{DIGIT_READ[d]})"


def _small_group(g):
    """1..9999 in any mix: 6100 / 6,100 / 6천1백 / 6천 100 / 육천백 / 육 천 백 ..."""
    alts = [str(g)]
    if g >= 1000:
        alts.append(f"{g:,}")
    if g < 10:
        alts.append(DIGIT_READ[g])
    else:
        for val, unit in SMALL:
            if g >= val:
                d, rest = divmod(g, val)
                lead = (rf"(?:(?:1|일)\s*)?{unit}" if d == 1 else _digit_alt(d) + r"\s*" + unit)
                alts.append(lead + (r"\s*" + _small_group(rest) if rest else ""))
                break
    return "(?:" + "|".join(dict.fromkeys(alts)) + ")"


def _int_regex(v):
    if v == 0:
        return "(?:0|영|공)"
    alts = [str(v)]
    if v >= 1000:
        alts.append(f"{v:,}")
    segs, rest = [], v
    for val, unit in BIG:
        q, rest = divmod(rest, val)
        if q:
            segs.append((r"(?:(?:1|일)\s*)?" if q == 1 else _small_group(q) + r"\s*") + unit)
    if segs:
        if rest:
            segs.append(_small_group(rest))
        alts.append(r"\s*".join(segs))
    else:
        alts.append(_small_group(v))
    if 1 <= v <= 99:
        alts.append(_native_regex(v))
    if v == 6:
        alts.append(r"유(?=\s*월)")
    if v == 10:
        alts.append(r"시(?=\s*월)")
    return "(?:" + "|".join(dict.fromkeys(alts)) + ")"


def _native_regex(v):
    """고유어 수사: 스물세 / 스물 셋 / 마흔 세 / 열아홉 / 스무 / 하나 ..."""
    tens, ones = divmod(v, 10)
    if ones:
        attr = NATIVE_ONES_ATTR[ones]
        one = f"(?:{attr}|{NATIVE_CARDINAL[attr]})" if attr in NATIVE_CARDINAL else attr
        return (NATIVE_TENS[tens] + r"\s*" if tens else "") + one
    return "(?:스무|스물)" if tens == 2 else NATIVE_TENS[tens]


def _num_regex(v):
    if "." in v:
        ip, fp = v.split(".")
        frac = r"\s*".join(_digit_alt(int(c)) for c in fp)
        return f"(?:{re.escape(v)}|{_int_regex(int(ip))}\\s*(?:\\.|점)\\s*{frac})"
    return _int_regex(int(v))


def _digits_regex(s):
    return r"[\s\-.,]*".join(_digit_alt(int(c)) for c in s)


@lru_cache(maxsize=None)
def item_pattern(kind, value):
    return re.compile(_digits_regex(value) if kind == "digits" else _num_regex(value))


def _boundary_ok(hyp, m, kind):
    s, e = m.span()
    text = m.group(0)
    before = hyp[:s].rstrip()
    if before:
        last = before[-1]
        if last.isdigit():
            return False
        # 33만 5000: the 만 belongs to a number. 하지만 3월: it does not.
        if last in UNIT_CHARS and len(before) > 1 and (before[-2].isdigit() or before[-2] in HANGUL_DIGITS + UNIT_CHARS):
            return False
        if last in ",." and len(before) > 1 and before[-2].isdigit():
            return False
    after = hyp[e:]
    if kind == "digits":
        if re.match(r"[\s\-.,]*\d", after):
            return False
    else:
        if re.match(r"[,.]?\d", after):
            return False
        if re.match(rf"\s*(?:\d|[{UNIT_CHARS}]|[{HANGUL_DIGITS}][{UNIT_CHARS}])", after):
            return False
        # 십일일 is 11일: a Hangul number directly followed by a Hangul digit and a counter
        # does not end there, so it does not count as 10.
        if (re.search(r"[가-힣]$", text) and after[:1] in HANGUL_DIGITS
                and not after[1:2].isspace() and _COUNTER_AFTER.match(after[1:])):
            return False
    if not re.search(r"\d", text):
        syllables = len(re.findall(r"[가-힣]", text))
        if kind != "digits" and syllables <= 2 and not _COUNTER_AFTER.match(after):
            return False
        if syllables == 1 and s > 0 and re.match(r"[가-힣]", hyp[s - 1]):
            return False
    return True


def _find(text, it, start):
    pat = item_pattern(it["t"], it["v"])
    while True:
        m = pat.search(text, start)
        if m is None or _boundary_ok(text, m, it["t"]):
            return m
        start = m.start() + 1


def _mask(text, span):
    s, e = span
    return text[:s] + " " * (e - s) + text[e:]


def match_items(hyp, items):
    """Match gold items against a hypothesis. Returns per-utterance counts.

    Required items are matched left to right. Optional items (numbers the reference writes in
    Hangul, e.g. 다섯 번째) are then looked up anywhere in what is left, so that a hypothesis
    writing them as digits is not punished for the leftover digit.
    """
    hyp = unicodedata.normalize("NFKC", hyp)
    hyp = re.sub(r"(?<=\d),(?=\d)", "", hyp)  # thousands separators, however misplaced (1715,000)
    rest, pos, ok = hyp, 0, []
    for it in items:
        if it.get("opt"):
            continue
        m = _find(hyp, it, pos)
        if m is not None:
            rest = _mask(rest, m.span())
            pos = m.end()
        ok.append(m is not None)
    for it in items:
        if it.get("opt"):
            m = _find(rest, it, 0)
            if m is not None:
                rest = _mask(rest, m.span())
    extra = bool(re.search(r"\d", rest))
    return {
        "items_ok": sum(ok),
        "items": len(ok),
        "extra_number": int(extra),
        "nem_value": int(all(ok) and not extra),
    }


_REF_DIGITS = re.compile(r"(?<![\d,.])\d+(?:-\d+)+(?!\d)")
_REF_NUM = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:\s?([만억조])(?!에))?(?![\d])")


def gold_from_text(text, category=None):
    """Derive gold numeric items from a written-form reference (Arabic numerals only)."""
    text = unicodedata.normalize("NFKC", text)
    if category in ("phone", "account"):
        return [{"t": "digits", "v": m.group(0).replace("-", "")} for m in _REF_DIGITS.finditer(text)]
    items = []
    for m in _REF_NUM.finditer(text):
        ip, frac, unit = m.group(1).replace(",", ""), m.group(2) or "", m.group(3)
        if unit:
            v = str(int(ip) * BIG_VALUE[unit])
        else:
            v = str(int(ip)) + frac
        items.append({"t": "num", "v": v})
    return items
