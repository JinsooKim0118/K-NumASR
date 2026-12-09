# Error analysis: whisper-small

`results_dev/details/whisper-small.csv`, categories phone, account: 238 wrong of 400 utterances.

| category | NEM | n |
|---|---|---|
| account | 32.0 | 200 |
| phone | 49.0 | 200 |

## Error types

One wrong utterance can have several errors.

| type | count |
|---|---|
| digit missing | 303 |
| digit changed | 48 |
| digit added | 21 |
| digits missing/added and changed | 9 |

## Where in the number

An error can have several tags (e.g. the last digit is also a group edge).

| position | count |
|---|---|
| group edge | 230 |
| repeated digit | 119 |
| middle | 100 |
| last digit | 97 |

## Changed digits (heard as)

| reference → output | count |
|---|---|
| 1(일) → 2(이) | 16 |
| 2(이) → 1(일) | 4 |
| 5(오) → 9(구) | 3 |
| 5(오) → 0(공) | 2 |
| 6(육) → 1(일) | 2 |
| 9(구) → 0(공) | 2 |
| 0(공) → 5(오) | 2 |
| 6(육) → 9(구) | 2 |
| 9(구) → 2(이) | 2 |
| 9(구) → 5(오) | 2 |
| 7(칠) → 6(육) | 1 |
| 8(팔) → 0(공) | 1 |
| 0(공) → 9(구) | 1 |
| 1(일) → 7(칠) | 1 |
| 8(팔) → 1(일) | 1 |

## Text right after a number that lost its last digit

| output text | count |
|---|---|
| 입니다. | 9 |
| 일로 해주시 | 3 |
| 으로 입금해 | 3 |
| 호 예금주는 | 3 |
| 을 만나요. | 2 |
| 로 해주시기 | 2 |
| 으로 해주시 | 2 |
| 일입니다. | 2 |
| 으로 연락주 | 2 |
| 이 맞나요? | 2 |
| 위로 해주시 | 2 |
| 위 예금 주 | 2 |
| 계좌로 보 | 2 |
| 로 입금해 | 2 |
| 예금주는 | 2 |

## NEM by voice

| voice | NEM | n |
|---|---|---|
| ko-KR-HyunsuMultilingualNeural | 44.0 | 134 |
| ko-KR-InJoonNeural | 42.1 | 133 |
| ko-KR-SunHiNeural | 35.3 | 133 |

## NEM by speed

| rate | NEM | n |
|---|---|---|
| +0% | 43.7 | 135 |
| +15% | 34.6 | 133 |
| -10% | 43.2 | 132 |

## Examples

**digit missing**

- `010-7105-6262` → `0107105662` (middle) — 고객센터 번호는 0107105-662입니다.
- `010-4915-4144` → `0104910414` (group edge, last digit, repeated digit) — 서연 씨 번호가 010-491-0414 만나요.
- `02-249-1198` → `02491198` (group edge, repeated digit) — 문인은 0249 1198로 해주시기 바랍니다.
- `1544-5848` → `15848` (group edge, repeated digit) — 수빈 씨 번호가 1호 서서 5, 8, 4, 8 맞나요?
- `010-1476-2472` → `0101476247` (group edge, last digit) — 고객센터 번호는 010 1476 247A입니다.
- `062-532-1925` → `10062532192` (group edge, last digit) — 주노 10번호가 06253 2192호 맞나요?

**digit changed**

- `010-4915-4144` → `0104910414` (group edge) — 서연 씨 번호가 010-491-0414 만나요.
- `010-7275-9352` → `01071759352` (middle) — 고객센터 번호는 0107175 9352입니다.
- `02-976-5774` → `029665774` (middle) — 고객센터 번호는 029-665774입니다.
- `031-806-9181` → `0310060918` (group edge) — 고객센터 번호는 03.10.06.0918일입니다.
- `053-921-6598` → `053916998` (middle) — 지형 씨 번호가 053 916998 맞나요?
- `1661-7884` → `26617884` (group edge) — 민수 씨 번호가 26617884 만나요.

**digit added**

- `02-672-7439` → `0267217439` (middle) — 제 전화번호는 0267 217439입니다.
- `062-532-1925` → `10062532192` (middle) — 주노 10번호가 06253 2192호 맞나요?
- `1577-0209` → `1015770209` (middle) — 한 10번호가 1577-0209 맞나요?
- `010-9481-3397` → `010948113397` (repeated digit) — 제 전화번호는 010948 113397입니다.
- `031-806-9181` → `0310060918` (middle) — 고객센터 번호는 03.10.06.0918일입니다.
- `010-8426-5960` → `0108465906` (middle) — 0108465906도 연락주세요.

**digits missing/added and changed**

- `02-6189-9079` → `02011899079` (group edge) — 문의는 02011899079로 해주시기 바랍니다.
- `031-382-4132` → `0313841315` (group edge, last digit) — 03-138-413-15 연락주세요.
- `010-6611-4195` → `010621419` (repeated digit) — 010621419으로 연락주세요.
- `804242-16-082811` → `804248081` (group edge) — 받는 분 계자는 우리 은행 804248081일 예금 주는 준호입니다.
- `1640-147-286025` → `26401472860202` (group edge, last digit) — 받는 분 계자는 국민은행 2640147-2860202호 예금주는 하은입니다.
- `9230-414-686597` → `9230468997` (middle) — 받는 분 계자는 국민은행 9230468997 예금주는 현우입니다.

