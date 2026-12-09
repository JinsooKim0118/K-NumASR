"""Compare the final leaderboard with the midterm one (results/midterm/leaderboard.csv).

The evaluation audio and the predictions of the midterm systems have not changed since the
midterm (commit a913064), so every difference comes from the scoring and from K-ITN. For each
midterm system the change is split into three steps:

  1. scorer cleanup   midterm K-ITN, today's format-based scorer (NEM_strict)
  2. K-ITN fixes      today's K-ITN, NEM_strict
  3. value scoring    today's primary metric (value-based NEM)

The midterm K-ITN is read from git (MIDTERM_COMMIT). Writes results/midterm_vs_final.md.
"""
import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from knumasr.itn import korean_itn
from knumasr.metrics import score_utterance

MIDTERM_COMMIT = "a913064"
NEW_KIND = [("Hellcat", "외부 팀 제출"), ("NumFT", "숫자 파인튜닝 (NumFT)"), ("qwen3", "비교 모델"), ("sensevoice", "비교 모델"),
            ("omniasr", "비교 모델"), ("seamless", "비교 모델")]


def load_midterm_itn():
    try:
        src = subprocess.run(["git", "show", f"{MIDTERM_COMMIT}:knumasr/itn.py"], capture_output=True,
                             text=True, encoding="utf-8", check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    path = os.path.join(tempfile.mkdtemp(), "itn_midterm.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("itn_midterm", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.korean_itn


def strict(rows, itn=None):
    ok = [score_utterance(r["ref"], itn(r["hyp"]) if itn else r["hyp"], items=[])["nem_strict"] for r in rows]
    return 100.0 * sum(ok) / len(ok)


def f1(x):
    return "-" if x is None else f"{x:.1f}"


def delta(a, b):
    if a is None or b is None:
        return "-"
    d = b - a
    return f"{d:+.1f}" if abs(d) >= 0.05 else "0.0"


def kind_of(name):
    for key, label in NEW_KIND:
        if key in name:
            return label
    return "기타"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--midterm", default="results/midterm/leaderboard.csv")
    ap.add_argument("--final", default="results/leaderboard.json")
    ap.add_argument("--pred_dir", default="predictions")
    ap.add_argument("--out", default="results/midterm_vs_final.md")
    args = ap.parse_args()

    with open(args.midterm, encoding="utf-8") as f:
        mid = {r["system"]: r for r in csv.DictReader(f)}
    with open(args.final, encoding="utf-8") as f:
        final = json.load(f)
    fin = {b["system"]: b for b in final}
    rank_all = {b["system"]: i for i, b in enumerate(final, 1)}
    same = [b["system"] for b in final if b["system"] in mid]  # midterm systems, in final value-NEM order
    rank_same = {s: i for i, s in enumerate(same, 1)}
    old_itn = load_midterm_itn()

    steps = {}
    for name in mid:
        base = name.replace("+K-ITN", "")
        path = os.path.join(args.pred_dir, base + ".jsonl")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        rows = [r for r in rows if r["category"] != "recorded" and not r["id"].startswith("rec_")]
        uses_itn = name.endswith("+K-ITN")
        steps[name] = {
            "scorer": strict(rows, old_itn if uses_itn else None) if (old_itn or not uses_itn) else None,
            "itn": strict(rows, korean_itn if uses_itn else None),
        }

    out = ["# 중간평가 vs 최종 결과", "",
           f"중간평가 결과는 `results/midterm/leaderboard.csv`(커밋 `{MIDTERM_COMMIT}`)에 그대로 보관했습니다. "
           "평가 세트(합성 300 + FLEURS 136 = 436 발화)와 중간평가 시스템의 예측은 그때와 같습니다. "
           "점수 차이는 모두 채점 방식과 K-ITN이 바뀐 데서 나옵니다.", "",
           "- 중간평가의 주 지표 `NEM`은 예측의 아라비아 숫자열이 정답 표기와 같아야 맞는 **표기 기준**이었습니다. 최종 결과의 `NEM_strict`와 같은 기준입니다.",
           "- 최종 결과의 주 지표 `NEM`은 숫자 **값**이 맞으면 맞는 값 기준입니다 (`6,700만 원` = `67,000,000원`).", ""]

    best_mid = min(mid.values(), key=lambda r: int(r["rank"]))
    best_fin = final[0]
    out += ["## 요약", "",
            "| | 중간평가 | 최종 |",
            "|---|---|---|",
            f"| 시스템 수 | {len(mid)} | {len(final)} |",
            f"| 1위 | {best_mid['system']} (표기 기준 {float(best_mid['NEM']):.1f}) | {best_fin['system']} (값 기준 {best_fin['overall']['NEM']:.1f}, 표기 기준 {best_fin['overall']['NEM_strict']:.1f}) |",
            "| 주 지표 | 표기 기준 NEM | 값 기준 NEM (표기 기준은 NEM_strict로 함께 보고) |", ""]
    ours = next((b for b in final if kind_of(b["system"]) != "외부 팀 제출"), None)
    if ours is not None and ours is not best_fin:
        out.insert(-2, f"| 우리 팀 최고 | {best_mid['system']} | {ours['system']} (값 기준 {ours['overall']['NEM']:.1f}, 표기 기준 {ours['overall']['NEM_strict']:.1f}) |")

    out += ["## 1. 중간평가 시스템의 점수 변화", "",
            "같은 시스템을 중간평가 기준(표기)과 최종 기준(값)으로 나란히 놓았습니다. 순위 비교가 공정하도록 '18개 중 순위'는 중간평가에 있던 시스템끼리만 매겼습니다.", "",
            "| 시스템 | 중간 순위 | 중간 NEM (표기) | 최종 NEM_strict (표기) | 최종 NEM (값) | 최종 순위 (18개 중) | 최종 순위 (전체) |",
            "|---|---|---|---|---|---|---|"]
    for name, r in sorted(mid.items(), key=lambda kv: int(kv[1]["rank"])):
        b = fin.get(name)
        out.append(f"| {name} | {r['rank']} | {float(r['NEM']):.1f} | {f1(b['overall']['NEM_strict'] if b else None)} | "
                   f"{f1(b['overall']['NEM'] if b else None)} | {rank_same.get(name, '-')} | {rank_all.get(name, '-')} |")

    out += ["", "## 2. 점수가 바뀐 이유 (단계별)", "",
            "중간 NEM에서 최종 NEM까지를 세 단계로 나눴습니다. 각 칸은 그 단계까지 반영한 점수이고, 괄호는 앞 단계 대비 변화입니다.", "",
            "1. **채점 규칙 정비**: 중간평가 K-ITN을 그대로 두고, 현재 표기 기준 채점기로 다시 채점",
            "2. **K-ITN 수정**: 현재 K-ITN으로 바꿔 표기 기준으로 채점 (= 최종 NEM_strict)",
            "3. **값 기준 채점**: 주 지표를 값 기준으로 바꿈 (= 최종 NEM)", "",
            "| 시스템 | 중간 NEM | 1. 채점 규칙 정비 | 2. K-ITN 수정 | 3. 값 기준 채점 |",
            "|---|---|---|---|---|"]
    for name, r in sorted(mid.items(), key=lambda kv: int(kv[1]["rank"])):
        s, b = steps.get(name), fin.get(name)
        if s is None or b is None:
            continue
        m = float(r["NEM"])
        itn_cell = f"{f1(s['itn'])} ({delta(s['scorer'], s['itn'])})" if name.endswith("+K-ITN") else "해당 없음"
        out.append(f"| {name} | {m:.1f} | {f1(s['scorer'])} ({delta(m, s['scorer'])}) | {itn_cell} | "
                   f"{b['overall']['NEM']:.1f} ({delta(s['itn'], b['overall']['NEM'])}) |")
    out += ["",
            "- **1단계**의 변화(+0.2~0.5, 1~2개 발화)는 중간평가 이후 고친 표기 기준 채점 규칙 두 가지에서 나옵니다. "
            "범위 표현 `10 - 11시`를 숫자 하나(`1011`)가 아니라 두 개(10, 11)로 보게 했고, "
            "숫자 묶음 사이 구분자는 하나만 허용해 `397258444, 19303`처럼 쉼표와 공백으로 끊긴 계좌번호는 다른 표기로 봅니다.",
            "- **2단계**는 K-ITN이 맞던 숫자를 망가뜨리던 경우(`5347 만나요` → `53470000나요` 등)를 고친 효과입니다. "
            "wav2vec2처럼 숫자를 전부 한글로 쓰는 모델에서 가장 크게 오릅니다. "
            "turbo+NumPrompt+K-ITN이 0.2 내려간 것은, 수정 후 K-ITN이 애매한 표기를 바꾸지 않고 그대로 두기 때문입니다.",
            "- **3단계**가 가장 큰 변화입니다. 값은 맞지만 표기가 달라 틀렸던 발화가 정답이 됩니다. "
            "K-ITN을 쓰지 않은 시스템일수록 크게 오르고(large-v3 +25.9), K-ITN을 쓴 시스템은 이미 표기를 맞췄기 때문에 적게 오릅니다."]
    if old_itn is None:
        out += ["", "> git에서 중간평가 K-ITN을 읽지 못해 1단계는 계산하지 않았습니다."]

    added = [b for b in final if b["system"] not in mid]
    out += ["", "## 3. 중간평가 이후 추가한 시스템", "",
            "| 전체 순위 | 시스템 | 종류 | NEM (값) | NEM_strict (표기) | NEM_syn | NEM_fleurs |",
            "|---|---|---|---|---|---|---|"]
    for b in added:
        out.append(f"| {rank_all[b['system']]} | {b['system']} | {kind_of(b['system'])} | {b['overall']['NEM']:.1f} | "
                   f"{b['overall']['NEM_strict']:.1f} | {b['synthetic']['NEM']:.1f} | {b['fleurs']['NEM']:.1f} |")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {args.out}: {len(mid)} midterm systems, {len(added)} added")


if __name__ == "__main__":
    main()
