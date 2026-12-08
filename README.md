# K-NumASR: Korean Numeric Speech Recognition Benchmark

전화번호, 계좌번호, 금액, 날짜·시간, 고유어 수량 표현처럼 **숫자가 포함된 한국어 발화**를 음성인식 모델이 얼마나 정확하게 받아쓰는지 평가하는 벤치마크입니다.
일반적인 CER은 숫자 한 자리 오류를 거의 감점하지 않지만, 실제 서비스(콜센터, 송금, 예약)에서는 한 자리만 틀려도 실패입니다. K-NumASR은 숫자 단위의 엄격한 지표로 이 차이를 측정합니다.

Speech Recognition Challenge 2026 (Ajou University) · Team 김진수

## 구성

```text
K-NumASR/
├── knumasr/
│   ├── korean_numbers.py    한국어 숫자 읽기 규칙 (한자어, 고유어, 자릿수 읽기, 유월/시월)
│   ├── itn.py               한국어 숫자 ITN (한글 숫자 표현 → 아라비아 숫자)
│   ├── value_match.py       값 기준 숫자 매칭 (정답 값 → 허용 표기 정규식)
│   └── metrics.py           NEM, NEM_strict, ItemAcc, DER, CER 계산
├── scripts/
│   ├── build_synthetic_text.py   유형별 템플릿 문장 생성 (쓰기형 정답 + 발음형 TTS 입력)
│   ├── synthesize_tts.py         TTS로 합성 음성 생성 (edge-tts, 실패 시 facebook/mms-tts-kor)
│   ├── build_fleurs_subset.py    google/fleurs ko_kr에서 숫자 포함 발화 추출
│   ├── annotate_numbers.py       정답 숫자 값 주석 생성 (data/*/numbers.jsonl)
│   ├── run_asr.py                Baseline / 제안 방법 추론
│   └── evaluate.py               지표 계산 및 리더보드 생성
├── notebooks/K_NumASR_Colab.ipynb   전체 파이프라인을 한 번에 실행하는 Colab 노트북
├── data/
│   ├── synthetic/   K-Num 합성 세트 (metadata.csv + numbers.jsonl + audio/*.flac)
│   └── fleurs_num/  FLEURS-ko 숫자 부분집합 (metadata.csv + numbers.jsonl + numbers_overrides.json + audio/*.flac)
├── tests/           Value-NEM 매칭, K-ITN 회귀 테스트
├── predictions/     시스템별 예측 결과 (jsonl)
└── results/         leaderboard.csv / leaderboard.md / leaderboard.json / details/
```

## Evaluation Dataset

| Subset | 출처 | 규모 | 설명 |
|---|---|---|---|
| K-Num Synthetic | 자체 구축 (템플릿 + TTS) | 5개 유형 × 60 = 300 발화 | phone, account, amount, datetime, native |
| FLEURS-Num | [google/fleurs](https://huggingface.co/datasets/google/fleurs) ko_kr dev+test | 136 발화 (dev 50 + test 86) | 실제 사람 낭독 음성, 정답에 아라비아 숫자 포함 |

- 합성 세트의 정답(`text`)은 쓰기형(예: `010-1234-5678`, `35,000원`, `23살`)이고, TTS 입력(`spoken`)은 발음형(예: `공일공 일이삼사 오육칠팔`, `삼만 오천 원`, `스물세 살`)입니다. 발음을 코드로 통제하기 때문에 TTS 엔진이 숫자를 임의로 읽는 문제를 피합니다.
- 유형별 특징
  - phone: 휴대전화, 지역번호, 대표번호. 자릿수 읽기(공/일/이…)
  - account: 은행별 계좌 형식(3-2-6, 4-3-6 등). 긴 자릿수 열
  - amount: 백 원 ~ 억 단위 금액. 만/억 단위 한자어 수사
  - datetime: 연월일(유월, 시월 등 불규칙 읽기 포함), 시각(시는 고유어, 분은 한자어)
  - native: 나이, 인원, 개수, 횟수. 고유어 수사(스물세 살, 열다섯 개)
- 합성 음성은 edge-tts 한국어 음성 3종(ko-KR-SunHiNeural, ko-KR-InJoonNeural, ko-KR-HyunsuMultilingualNeural)과 세 가지 발화 속도(+0%, +15%, -10%)를 순환해 만들었습니다.
- 전체 평가 세트는 436 발화이며 모든 음성은 16 kHz mono FLAC입니다.
- 생성은 `seed=2026`으로 고정되어 같은 문장이 재현됩니다.

## Metrics

| Metric | 설명 |
|---|---|
| **NEM** (Value Numeric Exact Match, 주 지표) ↑ | 발화 안의 모든 정답 숫자가 **값으로** 맞고, 정답에 없는 숫자가 추가되지 않은 발화의 비율 |
| NEM_strict (Format NEM) ↑ | 예측의 아라비아 숫자열이 정답 표기와 그대로 일치한 발화의 비율. 출력을 별도 변환 없이 바로 시스템에 넣을 수 있는지를 본다 |
| ItemAcc ↑ | 정답 숫자 항목 단위의 정확도 (부분 정답 반영) |
| DER (Digit Error Rate) ↓ | 숫자만 이어 붙인 문자열의 편집 거리 / 정답 숫자 수 (표기 기준) |
| CER (Character Error Rate) ↓ | 문장부호와 공백을 제거한 문자 오류율 |

### 값 기준 채점 (Value-NEM)

`결제하실 금액은 67,000,000원입니다.`에 대해 `6,700만 원`, `6천7백만원`, `육천 칠백 만 원`은 모두 같은 금액이므로 정답입니다. `670만 원`, `6,700만 5천 원`은 오답입니다.

1. **정답 값 주석**: 발화마다 숫자 항목을 `{"t": "num", "v": "67000000"}`(금액, 개수, 연도 등) 또는 `{"t": "digits", "v": "01058813998"}`(전화번호, 계좌번호)로 기록합니다 (`data/*/numbers.jsonl`). 합성 세트는 쓰기형 정답에서 자동으로 만들고, FLEURS는 자동 추출 결과를 검토해 한글로 적힌 수(`다섯 번째`)와 화자가 읽지 않은 괄호 안 수치(`(50 mi)`)를 선택 항목(`opt`)으로 지정했습니다 (`numbers_overrides.json`).
2. **허용 표기 생성**: 예측문을 ITN으로 변환하지 않습니다. 정답 값 하나하나를 그 값의 모든 한국어 표기를 받아들이는 정규식으로 펼친 뒤 예측문에서 순서대로 찾습니다. 아라비아 숫자, 자릿수 쉼표, `만/억/조` 혼합, 한자어 수사(띄어쓰기 무관), 고유어 수사(`스물세`, `마흔 세`), `유월/시월`, 자릿수 읽기(`공일공`)를 포함합니다. 평가기가 제안 방법(K-ITN)과 같은 코드를 쓰지 않으므로 순환 문제가 없습니다.
3. **오탐 방지**: `이`, `세`, `오`처럼 한두 음절짜리 한글 수는 일반 단어와 헷갈리므로 바로 뒤에 단위(`개`, `명`, `시`, `원`, `퍼센트` 등)가 올 때만 인정합니다. 숫자 앞뒤에 다른 숫자가 이어지면(`33만 5000`) 일치로 보지 않습니다. 매칭 후 남은 아라비아 숫자가 있으면 오답입니다.

전화번호와 계좌번호는 자릿수 열만 비교하므로 `010-1234-5678`, `010 1234 5678`, `공일공 일이삼사 오육칠팔`이 모두 같습니다. 범위 표현(`10 - 11시`, `1~3마리`)의 두 숫자는 따로 셉니다.

알려진 한계: 정답에 없는 한글 수가 예측에 추가된 경우는 잡지 않습니다. 단위 없이 조사가 바로 붙은 한두 음절 한글 수(`여섯이`)는 인정하지 않습니다.

## Baseline & Method

- Baseline: Whisper (tiny, base, small, medium, large-v3-turbo, large-v3), wav2vec2-xlsr-ko (CTC)
- 비교 모델 (중간 발표 이후 추가, `run_asr.py --type`): Qwen3-ASR 1.7B / 0.6B (`qwen`, LLM 디코더, NumPrompt는 `context`로 전달), SenseVoice-Small (`sensevoice`, `--itn`으로 모델 내장 ITN 사용), Omnilingual ASR CTC-1B / LLM-1B (`omni`), SeamlessM4T v2 large (`seamless`). 패키지 요구사항이 서로 달라 Colab 노트북은 모델별 가상환경에서 실행합니다.
- 제안 방법
  1. **K-ITN**: 한국어 숫자 표현(한자어, 고유어, 자릿수 읽기, 혼합 표기 `3만 5천`)을 아라비아 숫자로 바꾸는 규칙 기반 후처리
  2. **NumPrompt**: Whisper의 `prompt_ids`에 숫자 표기 예시 문장을 넣어 쓰기형 출력을 유도
  3. 두 방법의 결합

## Results

Colab GPU에서 greedy decoding(fp16)으로 측정했습니다. 단위는 %이고, 전체 NEM(값 기준) 순으로 정렬했습니다.

| rank | system | NEM | NEM_syn | NEM_fleurs | NEM_strict | ItemAcc | DER | CER | NEM_phone | NEM_account | NEM_amount | NEM_datetime | NEM_native |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | whisper-large-v3-turbo+NumPrompt+K-ITN | 91.1 | 88.7 | 96.3 | 85.1 | 93.7 | 4.8 | 4.9 | 71.7 | 76.7 | 98.3 | 98.3 | 98.3 |
| 2 | whisper-large-v3-turbo+NumPrompt | 91.1 | 88.7 | 96.3 | 72.0 | 93.7 | 12.2 | 6.9 | 71.7 | 76.7 | 98.3 | 98.3 | 98.3 |
| 3 | whisper-large-v3+K-ITN | 90.6 | 87.3 | 97.8 | 83.9 | 93.4 | 4.9 | 4.9 | 81.7 | 61.7 | 96.7 | 96.7 | 100.0 |
| 4 | whisper-large-v3 | 90.6 | 87.3 | 97.8 | 64.7 | 93.4 | 14.3 | 7.4 | 81.7 | 61.7 | 96.7 | 96.7 | 100.0 |
| 5 | whisper-large-v3-turbo+K-ITN | 90.4 | 88.0 | 95.6 | 83.7 | 93.2 | 5.3 | 5.1 | 68.3 | 75.0 | 98.3 | 98.3 | 100.0 |
| 6 | whisper-large-v3-turbo | 90.4 | 88.0 | 95.6 | 67.9 | 93.2 | 13.9 | 7.4 | 68.3 | 75.0 | 98.3 | 98.3 | 100.0 |
| 7 | whisper-medium+K-ITN | 86.7 | 81.0 | 99.3 | 82.8 | 90.2 | 4.9 | 5.3 | 60.0 | 53.3 | 95.0 | 98.3 | 98.3 |
| 8 | whisper-medium | 86.7 | 81.0 | 99.3 | 73.4 | 90.2 | 10.0 | 6.7 | 60.0 | 53.3 | 95.0 | 98.3 | 98.3 |
| 9 | whisper-small+K-ITN | 74.1 | 67.3 | 89.0 | 70.0 | 82.5 | 9.0 | 7.9 | 41.7 | 35.0 | 86.7 | 81.7 | 91.7 |
| 10 | whisper-small | 74.1 | 67.3 | 89.0 | 59.9 | 82.5 | 13.4 | 9.3 | 41.7 | 35.0 | 86.7 | 81.7 | 91.7 |
| 11 | whisper-small+NumPrompt+K-ITN | 72.0 | 65.7 | 86.0 | 69.3 | 81.5 | 11.3 | 9.4 | 36.7 | 21.7 | 83.3 | 90.0 | 96.7 |
| 12 | whisper-small+NumPrompt | 71.8 | 65.3 | 86.0 | 61.2 | 81.4 | 14.7 | 10.5 | 36.7 | 21.7 | 81.7 | 90.0 | 96.7 |
| 13 | wav2vec2-xlsr-ko+K-ITN | 55.3 | 49.0 | 69.1 | 43.1 | 66.6 | 43.5 | 25.4 | 1.7 | 3.3 | 86.7 | 91.7 | 61.7 |
| 14 | wav2vec2-xlsr-ko | 55.3 | 49.0 | 69.1 | 0.0 | 67.0 | 100.0 | 39.2 | 1.7 | 3.3 | 86.7 | 91.7 | 61.7 |
| 15 | whisper-base+K-ITN | 50.5 | 40.0 | 73.5 | 48.6 | 66.4 | 39.1 | 20.9 | 10.0 | 0.0 | 75.0 | 56.7 | 58.3 |
| 16 | whisper-base | 50.5 | 40.0 | 73.5 | 38.5 | 66.2 | 44.2 | 22.4 | 10.0 | 1.7 | 73.3 | 56.7 | 58.3 |
| 17 | whisper-tiny+K-ITN | 30.3 | 22.3 | 47.8 | 29.4 | 51.1 | 55.8 | 29.1 | 3.3 | 0.0 | 51.7 | 26.7 | 30.0 |
| 18 | whisper-tiny | 30.3 | 22.3 | 47.8 | 20.6 | 51.1 | 65.2 | 31.6 | 3.3 | 0.0 | 51.7 | 26.7 | 30.0 |

- 값 기준으로 채점하면 시스템과 그 `+K-ITN` 변형의 NEM이 같습니다 (turbo+NumPrompt 91.1 / 91.1, large-v3 90.6 / 90.6). K-ITN은 값을 바꾸지 않고 표기만 바꾸며, 그 효과는 NEM_strict에서 드러납니다 (turbo 67.9 → 83.7, large-v3 64.7 → 83.9, wav2vec2 0.0 → 43.1).
- 남은 오류는 대부분 전화번호와 계좌번호에서 자릿수가 빠지거나 바뀐 경우입니다 (1위 시스템 기준 phone 71.7, account 76.7). 표기 문제가 아니라 실제 인식 오류입니다.

### K-ITN 수정 이력

값 기준 평가를 도입하면서 K-ITN이 원래 맞던 출력의 값을 바꾸는 경우를 찾아 고쳤습니다. 수정 전에는 전체 예측 중 54개 발화에서 K-ITN이 맞던 숫자를 망가뜨렸고, 수정 후에는 0개입니다 (검토한 예외 3개 제외).

| 문제 | 수정 전 | 수정 후 |
|---|---|---|
| 아라비아 숫자 뒤 `만`으로 시작하는 단어를 단위로 오인 | `5347 만나요` → `53470000나요` | 그대로 둠 |
| 아라비아 숫자를 다시 계산하며 앞자리 0 삭제 | `051948214일` → `51948214일` | 그대로 둠 |
| 띄어 쓴 고유어 수사를 반만 변환 | `열 다섯 개` → `열 5개` | `15개` |
| 숫자 바로 뒤의 고유어를 별도 수로 변환 | `3세 개` → `33개` | 그대로 둠 |

규칙을 추가하거나 고칠 때는 `tests/test_itn.py`에 사례를 넣고 실행합니다. 이 테스트는 `predictions/`의 모든 예측에 K-ITN을 적용해, 예측이 원래 맞힌 정답 숫자를 K-ITN이 하나라도 잃으면 실패합니다.

자세한 발화별 결과는 `results/details/`에 있습니다.

## 실행 방법

### Colab (권장)

`notebooks/K_NumASR_Colab.ipynb`를 Colab에서 열고 GPU 런타임으로 `모두 실행`합니다.

### 로컬

```bash
pip install -r requirements.txt
python scripts/build_synthetic_text.py
python scripts/synthesize_tts.py --backend edge
python scripts/build_fleurs_subset.py
python scripts/run_asr.py --model openai/whisper-small --system whisper-small
python scripts/run_asr.py --model openai/whisper-small --system whisper-small+NumPrompt --prompt
# 비교 모델은 해당 패키지(qwen-asr, funasr, omnilingual-asr)를 따로 설치한 환경에서
python scripts/run_asr.py --model Qwen/Qwen3-ASR-1.7B --system qwen3-asr-1.7b --type qwen
python scripts/run_asr.py --model omniASR_CTC_1B_v2 --system omniasr-ctc-1b --type omni
python scripts/evaluate.py
```

`evaluate.py`는 `predictions/*.jsonl`을 모두 읽고, 각 시스템에 K-ITN을 적용한 `+K-ITN` 변형까지 함께 채점합니다. 정답 값은 `data/*/numbers.jsonl`에서 읽으며, 평가 세트를 새로 만들었다면 먼저 주석을 다시 생성합니다.

```bash
python scripts/annotate_numbers.py
python tests/test_value_match.py
python tests/test_itn.py
```

### 제출 형식

새 시스템은 아래 형식의 jsonl을 `predictions/`에 넣으면 리더보드에 추가됩니다.

```json
{"id": "phone_001", "category": "phone", "ref": "…", "hyp": "…"}
```

## License

- FLEURS: CC-BY-4.0 (Google)
- K-Num Synthetic: 연구 및 교육 목적의 평가용으로만 사용합니다. 합성 음성은 edge-tts(Microsoft) 또는 facebook/mms-tts-kor(CC-BY-NC-4.0)로 생성되었습니다.
- Code: MIT
