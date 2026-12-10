# Error analysis: whisper-small+NumFTv2

`results_dev/details/whisper-small+NumFTv2.csv`, categories phone, account: 49 wrong of 400 utterances.

| category | NEM | n |
|---|---|---|
| account | 83.0 | 200 |
| phone | 92.5 | 200 |

## Error types

One wrong utterance can have several errors.

| type | count |
|---|---|
| digit added | 28 |
| digit missing | 12 |
| digit changed | 11 |
| digits missing/added and changed | 5 |

## Where in the number

An error can have several tags (e.g. the last digit is also a group edge).

| position | count |
|---|---|
| middle | 20 |
| repeated digit | 20 |
| last digit | 19 |
| group edge | 12 |

## Changed digits (heard as)

| reference → output | count |
|---|---|
| 2(이) → 1(일) | 2 |
| 6(육) → 2(이) | 2 |
| 4(사) → 3(삼) | 1 |
| 5(오) → 9(구) | 1 |
| 4(사) → 5(오) | 1 |
| 9(구) → 5(오) | 1 |
| 5(오) → 1(일) | 1 |
| 2(이) → 5(오) | 1 |
| 1(일) → 6(육) | 1 |

## Text right after a number that lost its last digit

| output text | count |
|---|---|
| 해주시기 | 3 |
| 입니다. | 1 |
| 연락 주세 | 1 |
| 입금해 주 | 1 |
| 사용로 입 | 1 |

## NEM by voice

| voice | NEM | n |
|---|---|---|
| ko-KR-HyunsuMultilingualNeural | 88.8 | 134 |
| ko-KR-InJoonNeural | 88.0 | 133 |
| ko-KR-SunHiNeural | 86.5 | 133 |

## NEM by speed

| rate | NEM | n |
|---|---|---|
| +0% | 85.2 | 135 |
| +15% | 88.7 | 133 |
| -10% | 89.4 | 132 |

## Examples

**digit missing**

- `010-7105-6262` → `01071056222` (middle) — 고객 센터 번호는 010-7105-6222입니다.
- `1661-6212` → `16616221` (group edge, last digit) — 고객 센터 번호는 1661-6221입니다.
- `588-65-062979` → `5886506279` (middle) — 계좌번호는 하나은행 588-65-062Q79입니다.
- `750691-20-934558` → `750691209358` (repeated digit) — 받는 분 계좌는 하나은행 750691-20-9358, 예금주는 민수입니다.
- `842-36-882974` → `84236886274` (middle) — 계좌번호는 기업은행 842-36-8862-74입니다.
- `927-224022-04-140` → `9272240204140` (group edge, repeated digit) — 하나은행 927-22402-04-140로 입금해 주세요.

**digit added**

- `010-7105-6262` → `01071056222` (last digit, repeated digit) — 고객 센터 번호는 010-7105-6222입니다.
- `1588-7915` → `158879155` (last digit, repeated digit) — 문인은 1588-79-155로 해 주시기 바랍니다.
- `010-0540-6655` → `0100540665501005406655` (last digit) — 도윤 씨 번호가 010-0540-6655도 Yunxi 번호가 010-0540-6655, right?
- `02-8348-0188` → `02834801882` (last digit) — 제 전화 번호는 02-8348-01-882입니다.
- `010-7983-0084` → `010798300845` (last digit) — 010-7983-00845 연락 주세요.
- `1661-6212` → `16616221` (repeated digit) — 고객 센터 번호는 1661-6221입니다.

**digit changed**

- `010-4915-4144` → `01049154143` (group edge, last digit, repeated digit) — 서현 씨 번호가 010-4915-4143 맞나요?
- `02-672-7439` → `026717439` (group edge) — 제 전화 번호는 02-671-7439입니다.
- `053-921-6598` → `0539216998` (middle) — 지영 씨 번호가 053-921-6998 맞나요?
- `3601-106-281444` → `3601106281445` (group edge, last digit, repeated digit) — 카카오뱅크 3601-106-281445로 입금해 주세요.
- `9230-414-686597` → `9230414686557` (middle) — 받는 분 계좌는 국민은행 9230-414-686557, 예금주는 현우입니다.
- `127325-90-080890` → `11732590080890` (middle) — 동협 117325-90-080890로 입금해 주세요.

**digits missing/added and changed**

- `010-9543-4812` → `010954348115` (group edge, last digit) — 문인은 010-9543-48115 해주시기 바랍니다.
- `053-693-2842` → `0536932841555` (group edge, last digit) — 문인은 053-693284-1555 해주시기 바랍니다.
- `031-382-4132` → `03138241315` (group edge, last digit) — 031-382-41315 연락 주세요.
- `064-964-4972` → `064964497155` (group edge, last digit) — 문인은 064-964-497155 해주시기 바랍니다.
- `668-664800-06-482` → `668664800064815` (group edge, last digit) — 하나은행 668-664800-06-4815 입금해 주세요.

