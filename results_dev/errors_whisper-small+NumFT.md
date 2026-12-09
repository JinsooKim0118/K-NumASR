# Error analysis: whisper-small+NumFT

`results_dev/details/whisper-small+NumFT.csv`, categories phone, account: 52 wrong of 400 utterances.

| category | NEM | n |
|---|---|---|
| account | 80.5 | 200 |
| phone | 93.5 | 200 |

## Error types

One wrong utterance can have several errors.

| type | count |
|---|---|
| digit added | 24 |
| digit missing | 24 |
| digit changed | 10 |
| digits missing/added and changed | 2 |

## Where in the number

An error can have several tags (e.g. the last digit is also a group edge).

| position | count |
|---|---|
| repeated digit | 26 |
| middle | 23 |
| last digit | 16 |
| group edge | 13 |

## Changed digits (heard as)

| reference → output | count |
|---|---|
| 4(사) → 3(삼) | 2 |
| 0(공) → 9(구) | 2 |
| 2(이) → 1(일) | 2 |
| 5(오) → 9(구) | 1 |
| 5(오) → 2(이) | 1 |
| 9(구) → 2(이) | 1 |
| 6(육) → 0(공) | 1 |

## Text right after a number that lost its last digit

| output text | count |
|---|---|
| 맞나요? | 1 |
| 을 만나요? | 1 |
| 입니다. | 1 |
| -예금 주는 | 1 |
| 입금해 주 | 1 |

## NEM by voice

| voice | NEM | n |
|---|---|---|
| ko-KR-HyunsuMultilingualNeural | 87.3 | 134 |
| ko-KR-InJoonNeural | 87.2 | 133 |
| ko-KR-SunHiNeural | 86.5 | 133 |

## NEM by speed

| rate | NEM | n |
|---|---|---|
| +0% | 85.2 | 135 |
| +15% | 85.7 | 133 |
| -10% | 90.2 | 132 |

## Examples

**digit changed**

- `010-4915-4144` → `01049154143` (group edge, last digit, repeated digit) — 서현 씨 번호가 010-4915-4143 만나요.
- `010-7591-5990` → `01075915999` (group edge, last digit) — 문이는 010-7591-5999로 해 주시기 바랍니다.
- `053-921-6598` → `0539216998` (middle) — 지영 씨 번호가 053-921-6998 맞나요?
- `010-6452-5494` → `01064525493` (group edge, last digit) — 서현 씨 번호가 010-6452-5493 맞나요?
- `010-6990-8411` → `0106999841` (group edge) — 민수 씨 번호가 010-6999-841을 만나요?
- `828-912598-06-813` → `82891229806813` (middle) — 받는 분 계좌는 토스뱅크 828-912298-06-813. 예금 주는 수빈입니다.

**digit added**

- `1577-0209` → `1015770209` (middle) — 한 10원호가 1577-0209 맞나요?
- `010-5205-7270` → `010520572170` (middle) — 고객 센터 번호는 010-5205-72170입니다.
- `062-928-0125` → `06292801255` (last digit, repeated digit) — 제 전화 번호는 062-928-01255입니다.
- `1577-9922` → `1577992225` (last digit) — 문인은 1577-992225 해 주시기 바랍니다.
- `296261-17-707129` → `192626117707129` (middle) — 한불은 1926261-17-707129 계좌로 보내 드리겠습니다.
- `685-8157-3219-31` → `68581573219321` (middle) — 국민은행 685-8157-3219-321로 입금해 주세요.

**digit missing**

- `031-101-1771` → `031101771` (group edge, repeated digit) — 문이는 031-101771로 해 주시기 바랍니다.
- `010-0540-6655` → `0100540665` (group edge, last digit, repeated digit) — 도윤 씨 번호가 010-0540-665 맞나요?
- `010-8426-5960` → `0108465960` (middle) — 010-846-5960로 연락 주세요.
- `010-5422-7996` → `0105427996` (group edge, repeated digit) — 문인은 010-542-7996로 해 주시기 바랍니다.
- `010-6990-8411` → `0106999841` (group edge, last digit, repeated digit) — 민수 씨 번호가 010-6999-841을 만나요?
- `296261-17-707129` → `192626117707129` (middle) — 한불은 1926261-17-707129 계좌로 보내 드리겠습니다.

**digits missing/added and changed**

- `947375-89-022799` → `9473758901799` (repeated digit) — 받는 분 계좌는 카카오뱅크 9473-75-8901799 예금 주는 수빈입니다.
- `7654-040-901912` → `76540409019115` (group edge, last digit) — 우리은행 7654-040-9019115 입금해 주세요.

