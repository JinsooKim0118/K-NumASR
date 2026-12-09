"""Training sentences for fine-tuning, kept apart from the evaluation set.

The evaluation set (build_synthetic_text.py, seed 2026) must never be trained on. This script
uses its own carrier sentences, names, items and wider value ranges, a different seed, and
drops any sentence whose written form also appears in the evaluation metadata.
"""
import argparse
import csv
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from knumasr.korean_numbers import DIGIT_READ, month_read, native_read, sino_read

BANKS = ["SC제일은행", "부산은행", "대구은행", "새마을금고", "우체국", "수협", "케이뱅크", "씨티은행"]
NAMES = ["지훈", "예린", "성민", "유진", "태현", "다은", "승우", "나연"]
ITEMS = ["귤", "라면", "연필", "컵", "책", "양말", "계란", "풍선"]


def rand_digits(rng, k):
    return "".join(str(rng.randint(0, 9)) for _ in range(k))


def digit_read_var(rng, s):
    # People read 0 as 공 or 영 when giving numbers digit by digit.
    zero = "영" if rng.random() < 0.2 else "공"
    return "".join(zero if c == "0" else DIGIT_READ[int(c)] for c in s if c.isdigit())


def make_phone(rng):
    kind = rng.choice(["mobile", "mobile", "mobile", "seoul", "region", "rep", "internet"])
    if kind == "mobile":
        groups = ["010", rand_digits(rng, 4), rand_digits(rng, 4)]
    elif kind == "seoul":
        groups = ["02", rand_digits(rng, rng.choice([3, 4])), rand_digits(rng, 4)]
    elif kind == "region":
        groups = [rng.choice(["033", "041", "042", "043", "052", "054", "055", "061", "063"]), rand_digits(rng, 3), rand_digits(rng, 4)]
    elif kind == "rep":
        groups = [rng.choice(["1600", "1666", "1899", "1522", "1670"]), rand_digits(rng, 4)]
    else:
        groups = ["070", rand_digits(rng, 4), rand_digits(rng, 4)]
    written = "-".join(groups)
    spoken = " ".join(digit_read_var(rng, g) for g in groups)
    templates = [
        ("연락처는 {w}이에요.", "연락처는 {s}이에요."),
        ("{w} 번호로 문자 주세요.", "{s} 번호로 문자 주세요."),
        ("{n} 님 휴대폰은 {w}입니다.", "{n} 님 휴대폰은 {s}입니다."),
        ("배송 기사님 번호는 {w}예요.", "배송 기사님 번호는 {s}예요."),
        ("혹시 {w} 번호 맞으신가요?", "혹시 {s} 번호 맞으신가요?"),
        ("예약 확인은 {w}로 전화하시면 됩니다.", "예약 확인은 {s}로 전화하시면 됩니다."),
    ]
    tw, ts = rng.choice(templates)
    n = rng.choice(NAMES)
    return tw.format(w=written, n=n), ts.format(s=spoken, n=n)


def make_account(rng):
    layout = rng.choice([[3, 2, 6], [4, 3, 6], [3, 6, 2, 3], [6, 2, 6], [3, 4, 4, 2], [3, 3, 6], [4, 4, 4]])
    groups = [rand_digits(rng, k) for k in layout]
    written = "-".join(groups)
    spoken = " ".join(digit_read_var(rng, g) for g in groups)
    bank = rng.choice(BANKS)
    templates = [
        ("입금 계좌는 {b} {w}입니다.", "입금 계좌는 {b} {s}입니다."),
        ("{b} 계좌 {w}로 보내 줘.", "{b} 계좌 {s}로 보내 줘."),
        ("{n} 님 명의 {b} {w} 계좌입니다.", "{n} 님 명의 {b} {s} 계좌입니다."),
        ("자동이체 계좌를 {b} {w}로 변경해 주세요.", "자동이체 계좌를 {b} {s}로 변경해 주세요."),
        ("등록된 계좌번호 {w}가 맞습니까?", "등록된 계좌번호 {s}가 맞습니까?"),
    ]
    tw, ts = rng.choice(templates)
    n = rng.choice(NAMES)
    return tw.format(w=written, b=bank, n=n), ts.format(s=spoken, b=bank, n=n)


def make_amount(rng):
    scale = rng.choice(["tiny", "small", "mid", "mid", "large", "huge"])
    if scale == "tiny":
        v = rng.randint(1, 99) * 10
    elif scale == "small":
        v = rng.randint(10, 999) * 100
    elif scale == "mid":
        v = rng.randint(1000, 99999) * 100
    elif scale == "large":
        v = rng.randint(1000, 99999) * 1000
    else:
        v = rng.randint(1, 999) * 10**7
    written = f"{v:,}원"
    spoken = sino_read(v) + " 원"
    templates = [
        ("{w} 결제되었습니다.", "{s} 결제되었습니다."),
        ("이 가방은 {w}이에요.", "이 가방은 {s}이에요."),
        ("보증금 {w}을 입금했습니다.", "보증금 {s}을 입금했습니다."),
        ("대출 금액은 {w}입니다.", "대출 금액은 {s}입니다."),
        ("통장 잔액이 {w} 남았어요.", "통장 잔액이 {s} 남았어요."),
        ("택시비로 {w} 나왔어.", "택시비로 {s} 나왔어."),
    ]
    tw, ts = rng.choice(templates)
    return tw.format(w=written), ts.format(s=spoken)


def make_datetime(rng):
    if rng.random() < 0.5:
        y, m, d = rng.randint(1950, 2040), rng.randint(1, 12), rng.randint(1, 28)
        written = f"{y}년 {m}월 {d}일"
        spoken = f"{sino_read(y)} 년 {month_read(m)} {sino_read(d)} 일"
        templates = [
            ("{w}까지 제출해 주세요.", "{s}까지 제출해 주세요."),
            ("행사는 {w}에 열립니다.", "행사는 {s}에 열립니다."),
            ("우리는 {w}에 이사했어요.", "우리는 {s}에 이사했어요."),
            ("유효기간은 {w}까지입니다.", "유효기간은 {s}까지입니다."),
        ]
    else:
        ampm = rng.choice(["오전", "오후", "저녁", "새벽"])
        h, mi = rng.randint(1, 12), rng.randint(1, 59)
        written = f"{ampm} {h}시 {mi}분"
        spoken = f"{ampm} {native_read(h)} 시 {sino_read(mi)} 분"
        templates = [
            ("{w}까지 와 주세요.", "{s}까지 와 주세요."),
            ("수업은 {w}에 끝나요.", "수업은 {s}에 끝나요."),
            ("알람을 {w}로 맞춰 줘.", "알람을 {s}로 맞춰 줘."),
            ("비행기는 {w}에 도착합니다.", "비행기는 {s}에 도착합니다."),
        ]
    tw, ts = rng.choice(templates)
    return tw.format(w=written), ts.format(s=spoken)


def make_native(rng):
    kind = rng.choice(["age", "people", "items", "times", "hours"])
    if kind == "age":
        n = rng.randint(1, 99)
        pairs = [("우리 아들은 {w}살입니다.", "우리 아들은 {s} 살입니다."), ("그분 나이가 {w}살이래요.", "그분 나이가 {s} 살이래요.")]
    elif kind == "people":
        n = rng.randint(1, 99)
        pairs = [("직원 {w}명이 근무해요.", "직원 {s} 명이 근무해요."), ("{w}명 자리 있나요?", "{s} 명 자리 있나요?")]
    elif kind == "items":
        n = rng.randint(1, 50)
        item = rng.choice(ITEMS)
        pairs = [(f"{item} {{w}}개만 더 주세요.", f"{item} {{s}} 개만 더 주세요."), (f"{item} {{w}}개 남았어요.", f"{item} {{s}} 개 남았어요.")]
    elif kind == "times":
        n = rng.randint(1, 30)
        pairs = [("{w}번 넘게 시도했어요.", "{s} 번 넘게 시도했어요."), ("일주일에 {w}번 운동해요.", "일주일에 {s} 번 운동해요.")]
    else:
        n = rng.randint(1, 24)
        pairs = [("어제 {w}시간 잤어요.", "어제 {s} 시간 잤어요."), ("여기까지 {w}시간 걸렸다.", "여기까지 {s} 시간 걸렸다.")]
    tw, ts = rng.choice(pairs)
    return tw.format(w=n), ts.format(s=native_read(n))


MAKERS = {"phone": make_phone, "account": make_account, "amount": make_amount, "datetime": make_datetime, "native": make_native}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="train_data/synthetic/metadata.csv")
    ap.add_argument("--per_category", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--exclude_meta", nargs="*", default=["data/synthetic/metadata.csv", "data/recorded/sentences.csv",
                                                             "dev_data/synthetic/metadata.csv"],
                    help="evaluation and dev metadata whose sentences must not appear in the training set")
    args = ap.parse_args()
    if args.seed == 2026:
        raise SystemExit("seed 2026 builds the evaluation set; pick another seed")
    seen = set()
    for p in args.exclude_meta:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            seen.update(r["text"] for r in csv.DictReader(f))
    n_eval = len(seen)
    rng = random.Random(args.seed)
    rows = []
    for cat, fn in MAKERS.items():
        k = tries = 0
        while k < args.per_category:
            tries += 1
            if tries > args.per_category * 50:
                raise SystemExit(f"{cat}: could not find {args.per_category} new sentences")
            w, s = fn(rng)
            if w in seen:
                continue
            seen.add(w)
            k += 1
            rows.append({"id": f"train_{cat}_{k:04d}", "category": cat, "text": w, "spoken": s})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["id", "category", "text", "spoken"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out} ({n_eval} evaluation sentences excluded)")


if __name__ == "__main__":
    main()
