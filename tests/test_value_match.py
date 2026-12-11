"""Value-NEM regression cases. Run: python tests/test_value_match.py (or pytest)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from knumasr.metrics import extract_numbers
from knumasr.value_match import gold_from_text, match_items

# (reference, category, hypothesis, expected Value-NEM)
CASES = [
    # amounts: any valid surface form of the same value is correct
    ("결제하실 금액은 67,000,000원입니다.", "amount", "결제하실 금액은 6,700만 원입니다.", 1),
    ("결제하실 금액은 67,000,000원입니다.", "amount", "결제하실 금액은 67000000원입니다.", 1),
    ("결제하실 금액은 67,000,000원입니다.", "amount", "결제하실 금액은 육천 칠백 만 원입니다", 1),
    ("결제하실 금액은 67,000,000원입니다.", "amount", "결제하실 금액은 6천7백만원입니다.", 1),
    ("결제하실 금액은 67,000,000원입니다.", "amount", "결제하실 금액은 6,700만 5천 원입니다.", 0),
    ("결제하실 금액은 67,000,000원입니다.", "amount", "결제하실 금액은 670만 원입니다.", 0),
    ("결제하실 금액은 67,000,000원입니다.", "amount", "결제하실 금액은 육천칠백만 오천 원입니다.", 0),
    ("월급에서 26,100원이 빠져나갔다.", "amount", "월급에서 2만 6천 100원이 빠져나갔다.", 1),
    ("월급에서 26,100원이 빠져나갔다.", "amount", "월급에서 이만 육천 백 원이 빠져나갔다.", 1),
    ("월급에서 26,100원이 빠져나갔다.", "amount", "월급에서 2만 6천 원이 빠져나갔다.", 0),
    ("월급에서 3,021,000원이 빠져나갔다.", "amount", "월급에서 302만 천 원이 빠져나갔다.", 1),
    ("월급에서 1,880,000,000원이 빠져나갔다.", "amount", "월급에서 18억 8천만 원이 빠져나갔다.", 1),
    ("월급에서 1,880,000,000원이 빠져나갔다.", "amount", "월급에서 십 팔 억 팔천 만원이 빠져나갔다", 1),
    ("이번 달 관리비는 1,715,000원이 나왔어요.", "amount", "이번 달 관리비는 1715,000원이 나왔어요.", 1),
    ("이번 달 관리비는 1,715,000원이 나왔어요.", "amount", "이번 달 관리비는 17만 5천원이 나왔어요.", 0),
    # phone / account: digit strings, grouping and Hangul digit reading ignored
    ("수빈 씨 번호가 010-5881-3998 맞나요?", "phone", "수빈 씨 번호가 010 588 13998 만나요.", 1),
    ("수빈 씨 번호가 010-5881-3998 맞나요?", "phone", "수빈 씨 번호가 공일공 오팔팔일 삼구구팔이 맞나요", 1),
    ("수빈 씨 번호가 010-5881-3998 맞나요?", "phone", "수빈 씨 번호가 010-5881-39988 맞나요", 0),
    ("민수 씨 번호가 053-309-1141 맞나요?", "phone", "민수 씨 번호가 053-309-114에 맞나요?", 0),
    ("하은 씨 번호가 010-5500-8754 맞나요?", "phone", "하은 씨 번호가 010-500-875서 맞나요?", 0),
    # dates, times, native numerals
    ("2030년 3월 11일에 만나요.", "datetime", "2030년 3월 10일에 만나요.", 0),
    ("2030년 3월 11일에 만나요.", "datetime", "이천삼십 년 삼월 십일 일에 만나요", 1),
    ("저는 2013년 6월 14일에 태어났어요.", "datetime", "저는 2013년 유월 14일에 태어났어요.", 1),
    ("회의는 오후 1시 25분에 시작합니다.", "datetime", "회의는 오후 한 시 이십오 분에 시작합니다.", 1),
    ("회의는 오후 1시 25분에 시작합니다.", "datetime", "회의는 오후 1시 35분에 시작합니다.", 0),
    # 십일일 is 11일, not 10일; 십 일에 is 10일
    ("저는 2015년 1월 10일에 태어났어요.", "datetime", "저는 이천십오 년 일월 십일일에 태어났어요.", 0),
    ("저는 2015년 1월 10일에 태어났어요.", "datetime", "저는 이천십오 년 일월 십 일에 태어났어요.", 1),
    ("저는 2015년 1월 11일에 태어났어요.", "datetime", "저는 이천십오 년 일월 십일일에 태어났어요.", 1),
    ("빵 20개 주세요.", "native", "빵 스무 개 주세요.", 1),
    ("빵 20개 주세요.", "native", "빵 2개 주세요.", 0),
    ("제 동생은 43살이에요.", "native", "제 동생은 마흔 세 살이에요.", 1),
    # 줄, 병 count as counters; "이 줄" (this line) is not a number
    ("김밥 2줄 주세요.", "native", "김밥 두 줄 주세요.", 1),
    ("물 3병 주세요.", "native", "물 세 병 주세요.", 1),
    ("물 3병 주세요.", "native", "물 네 병 주세요.", 0),
    ("사과 2개를 이 줄에 놓아요.", "native", "사과 두 개를 이 줄에 놓아요.", 1),
    # FLEURS-style references
    ("오후 10 - 11시 사이", "fleurs", "오후 10시에서 11시 사이", 1),
    ("인구는 4만 명이 조금 안 된다.", "fleurs", "인구는 40000명이 조금 안 된다", 1),
    ("인구는 4만 명이 조금 안 된다.", "fleurs", "인구는 4명이 조금 안 된다", 0),
    ("폭탄 3개가 추가로 폭발했다.", "fleurs", "폭탄 세 개가 추가로 폭발했다.", 1),
    ("폭탄 3개가 추가로 폭발했다.", "fleurs", "폭탄 세기가 추가로 폭발했다.", 0),
    ("폭이 6마일이 되곤 한다.", "fleurs", "폭이 6만일이 되고 난다.", 0),
    ("100% 확실하다", "fleurs", "백프로 확실하다", 1),
    ("문서(75.6 cm x 62.2 cm)는", "fleurs", "칠십오 점 육 센티미터 곱하기 육십이 점 이 센티미터", 1),
    ("상이하지만, 3월 말 현재", "fleurs", "상이하지만 3월 말 현재", 1),
    ("1~3마리", "fleurs", "일부터 세마리", 1),
    ("1940년 8월 15일, 연합군은", "fleurs", "1940년 8월 15일 3 연합군은", 0),
]


def test_cases():
    bad = []
    for ref, cat, hyp, exp in CASES:
        got = match_items(hyp, gold_from_text(ref, cat))["nem_value"]
        if got != exp:
            bad.append((ref, hyp, exp, got))
    assert not bad, "\n".join(f"{r} | {h} | expected {e} got {g}" for r, h, e, g in bad)


def test_optional_item_does_not_steal():
    items = [{"t": "num", "v": "1", "opt": True}, {"t": "num", "v": "1"}, {"t": "num", "v": "116"}]
    assert match_items("첫 번째 경기는 1회전에서 116명", items)["nem_value"] == 1
    assert match_items("1번째 경기는 1회전에서 116명", items)["nem_value"] == 1


def test_range_not_merged_in_strict():
    assert extract_numbers("오후 10 - 11시") == ["10", "11"]
    assert extract_numbers("010-1234-5678") == ["01012345678"]


if __name__ == "__main__":
    test_cases()
    test_optional_item_does_not_steal()
    test_range_not_merged_in_strict()
    print(f"ok: {len(CASES) + 2} checks passed")
