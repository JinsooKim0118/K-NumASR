# Error analysis: whisper-large-v3-turbo+NumFTv2

`results_dev/details/whisper-large-v3-turbo+NumFTv2.csv`, categories phone, account: 23 wrong of 400 utterances.

| category | NEM | n |
|---|---|---|
| account | 91.5 | 200 |
| phone | 97.0 | 200 |

## Error types

One wrong utterance can have several errors.

| type | count |
|---|---|
| digit added | 11 |
| digit missing | 9 |
| digits missing/added and changed | 2 |
| digit changed | 2 |

## Where in the number

An error can have several tags (e.g. the last digit is also a group edge).

| position | count |
|---|---|
| repeated digit | 17 |
| middle | 7 |
| group edge | 4 |
| last digit | 1 |

## Changed digits (heard as)

| reference → output | count |
|---|---|
| 2(이) → 1(일) | 1 |
| 2(이) → 5(오) | 1 |

## Text right after a number that lost its last digit

| output text | count |
|---|---|
| 을 맞나요? | 1 |

## NEM by voice

| voice | NEM | n |
|---|---|---|
| ko-KR-HyunsuMultilingualNeural | 95.5 | 134 |
| ko-KR-InJoonNeural | 91.7 | 133 |
| ko-KR-SunHiNeural | 95.5 | 133 |

## NEM by speed

| rate | NEM | n |
|---|---|---|
| +0% | 95.6 | 135 |
| +15% | 94.0 | 133 |
| -10% | 93.2 | 132 |

## Examples

**digit missing**

- `053-921-6598` → `053916598` (middle) — 지영 씨 번호가 053-91-6598 맞나요?
- `010-5422-7996` → `0105427996` (group edge, repeated digit) — 문의는 010-542-7996로 해 주시기 바랍니다.
- `010-6990-8411` → `0106990841` (group edge, last digit, repeated digit) — 민수 씨 번호가 010-6990-841을 맞나요?
- `588-65-062979` → `58865066279` (middle) — 계좌번호는 하나은행 588-65-066279입니다.
- `750691-20-934558` → `7506912093458` (repeated digit) — 받는 분 계좌는 하나은행 750691-20-93458, 예금주는 민수입니다.
- `927-224022-04-140` → `9272240204140` (group edge, repeated digit) — 하나은행 927-22402-04-140로 입금해 주세요.

**digit added**

- `1577-2197` → `157722197` (repeated digit) — 제 전화번호는 1577-221-97입니다.
- `053-863-1826` → `05386318226` (repeated digit) — 제 전화번호는 053-863-18226입니다.
- `828-912598-06-813` → `828912559806813` (repeated digit) — 받는 분 계좌는 토스뱅크 828-9125598-06-813, 예금주는 수빈입니다.
- `588-65-062979` → `58865066279` (repeated digit) — 계좌번호는 하나은행 588-65-066279입니다.
- `358-45-311198` → `358455311198` (repeated digit) — 기업은행 358-455-311198로 입금해 주세요.
- `177-15-457080` → `177155457080` (repeated digit) — 환불은 177-155-457080 계좌로 보내 드리겠습니다.

**digits missing/added and changed**

- `010-9227-4249` → `0109174249` (repeated digit) — 문의는 010-917-4249로 해 주시기 바랍니다.
- `947375-89-022799` → `9473758901799` (repeated digit) — 받는 분 계좌는 카카오뱅크 9473-75-89-01799, 예금주는 수빈입니다.

**digit changed**

- `2211-072-282647` → `2211071282647` (group edge, repeated digit) — 기업은행 2211-071-282647로 입금해 주세요.
- `928-16-521673` → `92816551673` (middle) — 하나은행 928-16-551673로 입금해 주세요.

