# Error analysis: whisper-large-v3-turbo+NumFTv2

`results_dev/details/whisper-large-v3-turbo+NumFTv2.csv`, categories phone, account: 38 wrong of 400 utterances.

| category | NEM | n |
|---|---|---|
| account | 88.5 | 200 |
| phone | 92.5 | 200 |

## Error types

One wrong utterance can have several errors.

| type | count |
|---|---|
| digit added | 15 |
| digit changed | 9 |
| digit missing | 9 |
| digits missing/added and changed | 6 |

## Where in the number

An error can have several tags (e.g. the last digit is also a group edge).

| position | count |
|---|---|
| repeated digit | 17 |
| middle | 13 |
| group edge | 12 |
| last digit | 9 |

## Changed digits (heard as)

| reference → output | count |
|---|---|
| 2(이) → 1(일) | 6 |
| 9(구) → 2(이) | 2 |
| 5(오) → 9(구) | 1 |

## Text right after a number that lost its last digit

| output text | count |
|---|---|
| 해 주시기 | 2 |
| 을 맞나요? | 1 |
| 연락 주세 | 1 |

## NEM by voice

| voice | NEM | n |
|---|---|---|
| ko-KR-HyunsuMultilingualNeural | 94.0 | 134 |
| ko-KR-InJoonNeural | 89.5 | 133 |
| ko-KR-SunHiNeural | 88.0 | 133 |

## NEM by speed

| rate | NEM | n |
|---|---|---|
| +0% | 94.1 | 135 |
| +15% | 85.7 | 133 |
| -10% | 91.7 | 132 |

## Examples

**digit added**

- `02-249-1198` → `0222491198` (repeated digit) — 문의는 022-249-1198로 해 주시기 바랍니다.
- `1577-2197` → `157722197` (repeated digit) — 제 전화번호는 1577-221-97입니다.
- `053-863-1826` → `05386318226` (repeated digit) — 제 전화번호는 053-863-18226입니다.
- `828-912598-06-813` → `828921259806813` (middle) — 받는 분 계좌는 토스뱅크 828-9212598-06-813, 예금주는 수빈입니다.
- `358-45-311198` → `358455311198` (repeated digit) — 기업은행 358-455-311198로 입금해 주세요.
- `1640-147-286025` → `164014728602525` (last digit) — 받는 분 계좌는 국민은행 1640-147-28602525, 예금주는 하은입니다.

**digit changed**

- `02-672-7439` → `026717439` (group edge) — 제 전화 번호는 02-671-7439입니다.
- `02-7036-2993` → `0170362993` (group edge) — 고객센터 번호는 01-7036-2993입니다.
- `053-921-6598` → `053916998` (middle) — 지영 씨 번호가 053-91-6998 맞나요?
- `032-455-2595` → `0314552595` (group edge) — 고객센터 번호는 031-455-2595입니다.
- `010-9543-4812` → `01095434811` (group edge, last digit) — 문의는 010-9543-4811로 해 주시기 바랍니다.
- `588-65-062979` → `58865062279` (middle) — 계좌번호는 하나은행 588-65-062279입니다.

**digit missing**

- `053-921-6598` → `053916998` (middle) — 지영 씨 번호가 053-91-6998 맞나요?
- `010-8426-5960` → `0108465960` (middle) — 010-846-5960로 연락 주세요.
- `010-5422-7996` → `0105427996` (group edge, repeated digit) — 문의는 010-542-7996로 해 주시기 바랍니다.
- `010-6990-8411` → `0106990841` (group edge, last digit, repeated digit) — 민수 씨 번호가 010-6990-841을 맞나요?
- `750691-20-934558` → `7506912093458` (repeated digit) — 받는 분 계좌는 하나은행 750691-20-93458, 예금주는 민수입니다.
- `927-224022-04-140` → `9272240204140` (group edge, repeated digit) — 하나은행 927-22402-04-140로 입금해 주세요.

**digits missing/added and changed**

- `010-9227-4249` → `0109174249` (repeated digit) — 문의는 010-917-4249로 해 주시기 바랍니다.
- `053-693-2842` → `053693284155` (group edge, last digit) — 문의는 053-693284-155해 주시기 바랍니다.
- `02-5738-9472` → `02573894715` (group edge, last digit) — 02-5738-94715 연락 주세요.
- `1577-9922` → `157799215` (group edge, last digit, repeated digit) — 문의는 1577-99215 해 주시기 바랍니다.
- `947375-89-022799` → `9473758901799` (repeated digit) — 받는 분 계좌는 카카오뱅크 947375-8901799, 예금주는 수빈입니다.
- `928-16-521673` → `928165551673` (middle) — 하나은행 928-16-5551673로 입금해 주세요.

