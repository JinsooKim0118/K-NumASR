# Error analysis: whisper-large-v3-turbo

`results_dev/details/whisper-large-v3-turbo.csv`, categories phone, account: 92 wrong of 400 utterances.

| category | NEM | n |
|---|---|---|
| account | 71.5 | 200 |
| phone | 82.5 | 200 |

## Error types

One wrong utterance can have several errors.

| type | count |
|---|---|
| digit missing | 74 |
| digit changed | 25 |
| digit added | 5 |
| digits missing/added and changed | 3 |

## Where in the number

An error can have several tags (e.g. the last digit is also a group edge).

| position | count |
|---|---|
| group edge | 62 |
| repeated digit | 41 |
| middle | 23 |
| last digit | 23 |

## Changed digits (heard as)

| reference → output | count |
|---|---|
| 1(일) → 2(이) | 23 |
| 2(이) → 1(일) | 1 |
| 5(오) → 9(구) | 1 |

## Text right after a number that lost its last digit

| output text | count |
|---|---|
| 입니다. | 6 |
| 로 해주시기 | 2 |
| 계좌로 보 | 2 |
| 을 만나요. | 1 |
| 맞나요? | 1 |
| 를 맞나요? | 1 |
| 치 맞나요? | 1 |
| 호입니다. | 1 |
| 이 맞나요? | 1 |
| 로 예금주는 | 1 |
| 사용로 입 | 1 |
| 예금주는 | 1 |
| 을 이어 예 | 1 |
| 으로 입금해 | 1 |

## NEM by voice

| voice | NEM | n |
|---|---|---|
| ko-KR-HyunsuMultilingualNeural | 79.9 | 134 |
| ko-KR-InJoonNeural | 75.2 | 133 |
| ko-KR-SunHiNeural | 75.9 | 133 |

## NEM by speed

| rate | NEM | n |
|---|---|---|
| +0% | 80.0 | 135 |
| +15% | 75.2 | 133 |
| -10% | 75.8 | 132 |

## Examples

**digit missing**

- `031-305-7481` → `031357481` (middle) — 고객센터 번호는 03135-7481입니다.
- `010-2792-8271` → `0102792827` (group edge, last digit) — 서현씨 번호가 010-279-2827을 만나요.
- `010-0540-6655` → `0100540665` (group edge, last digit, repeated digit) — 도윤 씨 번호가 010-0540-665 맞나요?
- `010-6926-5868` → `0106965868` (middle) — 고객센터 번호는 010-696-5868입니다.
- `02-2622-4422` → `022622442` (group edge, last digit, repeated digit) — 문의는 02-2622-442로 해주시기 바랍니다.
- `053-921-6598` → `053916598` (middle) — 지영씨 번호가 053916598 맞나요?

**digit changed**

- `1661-7884` → `26617884` (group edge) — 민수씨 번호가 26617884 맞나요?
- `1661-1749` → `26611749` (group edge) — 2661-1749로 연락 주세요.
- `010-9543-4812` → `01095434811` (group edge, last digit) — 문의는 010-9543-4811로 해주시기 바랍니다.
- `010-1965-7307` → `01019697307` (group edge) — 010-1969-7307로 연락주세요.
- `1661-5808` → `26615808` (group edge) — 2661-5808로 연락주세요.
- `1661-6212` → `26616212` (group edge) — 고객센터 번호는 26616212입니다.

**digits missing/added and changed**

- `010-6990-8411` → `0106990842` (group edge, last digit, repeated digit) — 민수 씨 번호가 010-699-0842를 맞나요?
- `220-91-017928` → `20201017928` (group edge) — 환불은 20201-017928 계좌로 보내드리겠습니다.
- `7578-340-999415` → `757834099942` (group edge, last digit) — 받는 분 계좌는 토스뱅크 7578-340-99942로 예금주는 하은입니다.

**digit added**

- `02-0441-9119` → `02044919` (middle) — 고객센터 번호는 02044-919입니다.
- `1640-147-286025` → `264014728602525` (last digit) — 받는 분 계좌는 국민은행 2640147 28602525 예금주는 하은입니다.
- `552-10-952412` → `5211095241` (repeated digit) — 계좌번호는 신한은행 521-10-95241입니다.
- `822008-61-277635` → `822200861277635` (repeated digit) — 계좌번호는 국민은행 822-2008-612-77635입니다.
- `108-646161-19-280` → `10864661619280` (repeated digit) — 받는 분 계좌는 기업은행 108-646-616-19280 예금주는 하은입니다.

