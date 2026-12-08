"""Write the gold numeric items used by Value-NEM to data/<subset>/numbers.jsonl.

Items are derived from the written-form reference (Arabic numerals). Sentences listed in
<subset>/numbers_overrides.json (keyed by reference text) use the hand-checked list instead.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from knumasr.value_match import gold_from_text


def annotate(meta_path):
    base = os.path.dirname(meta_path)
    ov_path = os.path.join(base, "numbers_overrides.json")
    overrides = {}
    if os.path.exists(ov_path):
        with open(ov_path, encoding="utf-8") as f:
            overrides = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    out, used = [], set()
    with open(meta_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["text"] in overrides:
                items, src = overrides[r["text"]], "manual"
                used.add(r["text"])
            else:
                items, src = gold_from_text(r["text"], r["category"]), "auto"
            if not items:
                print(f"warning: no numbers found in {r['id']}: {r['text']}")
            out.append({"id": r["id"], "category": r["category"], "text": r["text"], "items": items, "source": src})
    for k in set(overrides) - used:
        print(f"warning: override not used (text not found): {k[:40]}...")
    path = os.path.join(base, "numbers.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"{path}: {len(out)} utterances, {sum(len(o['items']) for o in out)} items, "
          f"{sum(o['source'] == 'manual' for o in out)} manual")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", nargs="+", default=["data/synthetic/metadata.csv", "data/fleurs_num/metadata.csv"])
    args = ap.parse_args()
    for m in args.meta:
        annotate(m)


if __name__ == "__main__":
    main()
