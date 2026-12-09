"""Break down digit-string errors (phone, account) of one system into error types.

Meant for the dev set (dev_data/), never for choosing changes from the evaluation set.

    python scripts/analyze_errors.py --details results_dev/details/whisper-large-v3-turbo+NumFT.csv
"""
import argparse
import collections
import csv
import difflib
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from knumasr.itn import korean_itn

READ = "공일이삼사오육칠팔구"
NUM = re.compile(r"\d[\d\- ]*\d|\d")


def ref_number(text):
    m = re.search(r"\d[\d-]*\d", text)
    return m.group(0) if m else ""


def hyp_number(text):
    """Digits the system wrote (Korean digit words turned into digits first), and the text right after them."""
    text = korean_itn(text)
    spans = list(NUM.finditer(text))
    if not spans:
        return "", ""
    digits = "".join(re.sub(r"\D", "", m.group(0)) for m in spans)
    return digits, text[spans[-1].end():spans[-1].end() + 6].strip()


def positions(ref):
    """Per digit index of ref: set of tags (last, group edge, repeated)."""
    groups = ref.split("-")
    digits = ref.replace("-", "")
    tags, i = [], 0
    for g in groups:
        for j in range(len(g)):
            t = set()
            if j in (0, len(g) - 1):
                t.add("group edge")
            tags.append(t)
            i += 1
    for i, d in enumerate(digits):
        if (i > 0 and digits[i - 1] == d) or (i + 1 < len(digits) and digits[i + 1] == d):
            tags[i].add("repeated digit")
    if tags:
        tags[-1].add("last digit")
    return tags


def classify(ref, hyp_digits):
    rd = ref.replace("-", "")
    if not hyp_digits:
        return [("no number", None, "")], rd
    if rd == hyp_digits:
        return [("digits right, rest wrong", None, "")], rd
    tags = positions(ref)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, rd, hyp_digits, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        where = set().union(*(tags[i] for i in range(i1, i2))) if i2 > i1 else set()
        if op == "insert":
            left, right = rd[i1 - 1:i1], rd[i1:i1 + 1]
            if hyp_digits[j1:j2] in (left, right):
                where.add("repeated digit")
            if i1 == len(rd):
                where.add("last digit")
        kind = {"delete": "digit missing", "insert": "digit added"}.get(op)
        if op == "replace":
            kind = "digit changed" if i2 - i1 == j2 - j1 else "digits missing/added and changed"
        out.append((kind, (rd[i1:i2], hyp_digits[j1:j2]), ", ".join(sorted(where)) or "middle"))
    return out, rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--details", required=True, help="results_dev/details/<system>.csv from evaluate.py")
    ap.add_argument("--meta", default="dev_data/synthetic/metadata.csv", help="for voice and speed of each utterance")
    ap.add_argument("--cats", nargs="+", default=["phone", "account"])
    ap.add_argument("--out", default=None, help="markdown report (default: next to the details file)")
    args = ap.parse_args()
    meta = {}
    if os.path.exists(args.meta):
        with open(args.meta, encoding="utf-8") as f:
            meta = {r["id"]: r for r in csv.DictReader(f)}
    with open(args.details, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["category"] in args.cats]
    system = os.path.basename(args.details)[:-4]
    kinds, wheres, confusions, tails = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    examples = collections.defaultdict(list)
    by_voice, by_rate, by_cat = (collections.defaultdict(lambda: [0, 0]) for _ in range(3))
    wrong = 0
    for r in rows:
        m = meta.get(r["id"], {})
        ok = r["nem"] == "1"
        for key, d in ((m.get("voice", "?"), by_voice), (m.get("rate", "?"), by_rate), (r["category"], by_cat)):
            d[key][0] += ok
            d[key][1] += 1
        if ok:
            continue
        wrong += 1
        ref = ref_number(r["ref"])
        hd, tail = hyp_number(r["hyp"])
        errs, rd = classify(ref, hd)
        for kind, pair, where in errs:
            kinds[kind] += 1
            for tag in where.split(", "):
                wheres[tag] += 1
            if kind == "digit changed":
                for a, b in zip(*pair):
                    if a != b:
                        confusions[f"{a}({READ[int(a)]}) → {b}({READ[int(b)]})"] += 1
            if "last digit" in where and kind in ("digit missing", "digits missing/added and changed"):
                tails[tail or "(끝)"] += 1
            if len(examples[kind]) < 6:
                examples[kind].append(f"`{ref}` → `{hd or '-'}` ({where}) — {r['hyp']}")
    pct = lambda a, b: f"{100 * a / b:.1f}" if b else "-"
    L = [f"# Error analysis: {system}", "",
         f"`{args.details}`, categories {', '.join(args.cats)}: {wrong} wrong of {len(rows)} utterances.", "",
         "| category | NEM | n |", "|---|---|---|"]
    L += [f"| {k} | {pct(*v)} | {v[1]} |" for k, v in sorted(by_cat.items())]
    L += ["", "## Error types", "", "One wrong utterance can have several errors.", "", "| type | count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in kinds.most_common()]
    L += ["", "## Where in the number", "", "An error can have several tags (e.g. the last digit is also a group edge).", "", "| position | count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in wheres.most_common()]
    L += ["", "## Changed digits (heard as)", "", "| reference → output | count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in confusions.most_common(15)]
    L += ["", "## Text right after a number that lost its last digit", "", "| output text | count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in tails.most_common(15)]
    L += ["", "## NEM by voice", "", "| voice | NEM | n |", "|---|---|---|"]
    L += [f"| {k} | {pct(*v)} | {v[1]} |" for k, v in sorted(by_voice.items())]
    L += ["", "## NEM by speed", "", "| rate | NEM | n |", "|---|---|---|"]
    L += [f"| {k} | {pct(*v)} | {v[1]} |" for k, v in sorted(by_rate.items())]
    L += ["", "## Examples", ""]
    for k, ex in examples.items():
        L += [f"**{k}**", ""] + [f"- {e}" for e in ex] + [""]
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(args.details)), f"errors_{system}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    print(f"... wrote {out}")


if __name__ == "__main__":
    main()
