# Error analysis: whisper-large-v3-turbo+NumFT

`results_dev/details/whisper-large-v3-turbo+NumFT.csv`, categories phone, account: 28 wrong of 400 utterances.

| category | NEM | n |
|---|---|---|
| account | 89.5 | 200 |
| phone | 96.5 | 200 |

## Error types

One wrong utterance can have several errors.

| type | count |
|---|---|
| digit missing | 18 |
| digit added | 6 |
| digit changed | 5 |

## Where in the number

An error can have several tags (e.g. the last digit is also a group edge).

| position | count |
|---|---|
| repeated digit | 15 |
| middle | 9 |
| group edge | 8 |
| last digit | 6 |

## Changed digits (heard as)

| reference → output | count |
|---|---|
| 9(구) → 5(오) | 1 |
| 5(오) → 9(구) | 1 |
| 5(오) → 2(이) | 1 |
| 2(이) → 1(일) | 1 |
| 1(일) → 2(이) | 1 |

## Text right after a number that lost its last digit

| output text | count |
|---|---|
| 을 만나요. | 1 |
| 이후. 예 | 1 |

## NEM by voice

| voice | NEM | n |
|---|---|---|
| ko-KR-HyunsuMultilingualNeural | 94.8 | 134 |
| ko-KR-InJoonNeural | 91.0 | 133 |
| ko-KR-SunHiNeural | 93.2 | 133 |

## NEM by speed

| rate | NEM | n |
|---|---|---|
| +0% | 93.3 | 135 |
| +15% | 92.5 | 133 |
| -10% | 93.2 | 132 |

## Examples

**digit missing**

- `053-921-6598` → `053916558` (middle) — 지영 씨 번호가 053-91-6558 맞나요?
- `010-9227-4249` → `0109274249` (repeated digit) — 문의는 010-927-4249로 해 주시기 바랍니다.
- `010-5422-7996` → `0105427996` (group edge, repeated digit) — 문의는 010-542-7996로 해주시기 바랍니다.
- `010-6990-8411` → `0106990841` (group edge, last digit, repeated digit) — 민수 씨 번호가 010-6990-841을 만나요.
- `588-65-062979` → `5886506279` (middle) — 계좌번호는 하나은행 588-65-062끼79입니다.
- `750691-20-934558` → `7506912093458` (repeated digit) — 받는 분 계좌는 하나은행 750691-20-93458. 예금주는 민수입니다.

**digit changed**

- `053-921-6598` → `053916558` (middle) — 지영 씨 번호가 053-91-6558 맞나요?
- `010-1965-7307` → `01019697307` (group edge) — 010-1969-7307로 연락 주세요.
- `010-8752-2455` → `01087522452` (group edge, last digit, repeated digit) — 제 전화번호는 010-8752-2452입니다.
- `127325-90-080890` → `11732590080890` (middle) — 농협 117325-90-080890로 입금해 주세요.
- `108-646161-19-280` → `10864626119280` (middle) — 받는 분 계좌는 기업은행 108-646261-19-280. 예금주는 하은입니다.

**digit added**

- `1577-6332` → `157763322` (last digit, repeated digit) — 고객 센터 번호는 1577-63322입니다.
- `1640-147-286025` → `164014728602525` (last digit) — 받는 분 계좌는 국민은행 1640-147-2860-2525, 예금주는 하은입니다.
- `433-158766-12-631` → `433158766126312` (last digit) — 계좌번호는 농협 433-15876612-6312입니다.
- `4426-356-652499` → `44226356652499` (repeated digit) — 환불은 44226-356-652499 계좌로 보내드리겠습니다.
- `692692-03-072360` → `692269203072360` (repeated digit) — 받는 분 계좌는 기업은행 69226-92-03-072360. 예금주는 준호입니다.
- `593-9689-3826-39` → `59396893822639` (repeated digit) — 환불은 593-9689-38226-39 계좌로 보내드리겠습니다.

