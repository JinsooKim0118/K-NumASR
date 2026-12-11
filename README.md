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
│   ├── build_train_text.py       파인튜닝용 학습 문장 생성 (평가 세트와 분리)
│   ├── train_whisper.py          Whisper LoRA 파인튜닝 (NumFT)
│   ├── analyze_errors.py         전화번호·계좌번호 오류를 종류·위치별로 분류 (dev 세트용)
│   └── evaluate.py               지표 계산 및 리더보드 생성
├── notebooks/K_NumASR_Colab.ipynb   전체 파이프라인을 한 번에 실행하는 Colab 노트북
├── notebooks/K_NumASR_NumFT_dev.ipynb, K_NumASR_NumFTv2.ipynb   NumFT 학습과 dev 분석만 하는 Colab 노트북
├── notebooks/K_NumASR_Recorded.ipynb   직접 녹음 세트 추론과 채점 Colab 노트북
├── data/
│   ├── synthetic/   K-Num 합성 세트 (metadata.csv + numbers.jsonl + audio/*.flac)
│   ├── fleurs_num/  FLEURS-ko 숫자 부분집합 (metadata.csv + numbers.jsonl + numbers_overrides.json + audio/*.flac)
│   └── recorded/    직접 녹음한 평가 전용 세트 50문장 (metadata.csv + numbers.jsonl + audio/*.flac)
├── dev_data/synthetic/  dev 세트 (학습 데이터 설계와 오류 분석용, 평가·학습에 쓰지 않음)
├── tests/           Value-NEM 매칭, K-ITN 회귀 테스트
├── predictions/     시스템별 예측 결과 (jsonl)
├── results/         leaderboard.csv / leaderboard.md / leaderboard.json / details/
├── predictions_dev/ dev 세트 예측 결과
├── results_dev/     dev 세트 점수와 오류 분석 (errors_*.md)
├── predictions_recorded/ 직접 녹음 세트 예측 결과
└── results_recorded/     직접 녹음 세트 점수
```

## Evaluation Dataset

| Subset | 출처 | 규모 | 설명 |
|---|---|---|---|
| K-Num Synthetic | 자체 구축 (템플릿 + TTS) | 5개 유형 × 60 = 300 발화 | phone, account, amount, datetime, native |
| FLEURS-Num | [google/fleurs](https://huggingface.co/datasets/google/fleurs) ko_kr dev+test | 136 발화 (dev 50 + test 86) | 실제 사람 낭독 음성, 정답에 아라비아 숫자 포함 |
| K-Num Recorded (별도) | 자체 녹음 (휴대폰 음성 메모, 화자 1명) | 5개 유형 × 10 = 50 발화 | 리더보드와 따로 채점하는 평가 전용 세트. 아래 "직접 녹음 세트" 참고 |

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
  4. **NumFT**: 숫자 발화로 Whisper를 LoRA 파인튜닝 (아래 "숫자 파인튜닝" 참고)

### 숫자 파인튜닝 (NumFT)

평가 세트는 학습에 쓰지 않습니다. 학습 데이터는 평가 세트와 다음처럼 분리했습니다.

| 학습 데이터 | 규모 | 평가 세트와 분리한 방법 |
|---|---|---|
| 합성 문장 (`build_train_text.py`) | 5개 유형 × 600 = 3,000 | 다른 문장 틀·이름·은행·물건과 더 넓은 값 범위, seed 7. 평가 문장과 같은 문장은 제외 |
| 합성 음성 (`synthesize_tts.py --train`) | 위와 같음 | 평가에 쓴 ko-KR 음성 3종 대신 다국어 음성 7종, 다른 속도·피치. 학습 전 음성별로 whisper-large-v3-turbo의 인식 정확도를 확인해 한국어를 제대로 읽지 못하는 음성은 제외 |
| FLEURS train (`build_fleurs_subset.py --train`) | 숫자 포함 619 + 일반 500 | 평가는 dev+test만 사용. 평가 문장과 문장 id나 문장이 같은 발화는 제외 |

`train_whisper.py`는 학습 데이터에 평가 세트의 발화 id나 문장이 하나라도 있으면 학습을 거부합니다. LoRA(r=32, attention과 FFN)로 학습한 뒤 원래 모델에 합쳐 저장하므로, `run_asr.py --model checkpoints/...`로 다른 Whisper와 똑같이 추론합니다. 합성 음성만 오르고 FLEURS(실제 음성)가 오르지 않으면 합성 음성에 맞춰진 것이므로, 두 세트 점수를 함께 봅니다.

두 모델 모두 학습 3,914 발화, 검증 205 발화로 3 epoch 학습했습니다 (`results/train/*+NumFT.json`).

| 모델 | step | Colab 학습 시간 | 검증 손실 |
|---|---|---|---|
| whisper-small+NumFT | 732 | 약 24분 | 0.795 → 0.108 |
| whisper-large-v3-turbo+NumFT | 734 | 약 1시간 37분 | 0.754 → 0.070 |

검증 손실은 두 모델 모두 마지막까지 다시 오르지 않았습니다. turbo는 처음 학습한 체크포인트를 잃어버려 같은 설정과 seed로 다시 학습했고, 리더보드는 다시 학습한 모델의 결과입니다. 처음 모델(NEM 95.0)과 다시 학습한 모델(95.2)의 차이는 1 발화로, GPU 연산의 비결정성에서 오는 차이입니다. 따라서 1~2 발화(0.2~0.5%p) 차이는 의미 있는 차이로 보지 않습니다.

### dev 세트

학습 데이터를 어떻게 바꿀지(예: 어떤 유형을 더 넣을지)는 평가 세트가 아니라 dev 세트의 결과로 정합니다. 평가 세트의 오답을 보고 학습 데이터를 고치면 평가 점수만 오르고 실제 성능은 확인할 수 없기 때문입니다.

| | 평가 합성 세트 | dev 세트 (`dev_data/synthetic`) |
|---|---|---|
| 문장 | seed 2026, 유형별 60 | seed 2027, 전화번호·계좌번호 200, 나머지 유형 50 (총 550) |
| 음성 | ko-KR 음성 3종, 속도 3가지 | 같음 |
| 용도 | 최종 점수 | 오류 분석, 학습 데이터·설정 선택 |

- **dev 문장 분리:** 평가 문장, 녹음 문장, 학습 문장과 같은 문장은 dev에서 제외했습니다.
- **학습 문장 분리:** 학습 문장 생성(`build_train_text.py`)과 학습(`train_whisper.py`)은 dev 문장을 제외하거나, 섞이면 학습을 거부합니다.
- **전화번호·계좌번호 비중:** 오류 원인을 나눠 볼 만큼 오답을 모으려고 많이 넣었습니다.
- **결과 위치:** 결과는 `results_dev/`에 따로 저장하고 리더보드에는 넣지 않습니다.

dev 세트 결과 (`results_dev/leaderboard.md`, NEM %):

| 시스템 | 전체 | 전화번호 | 계좌번호 | 금액 | 날짜·시간 | 고유어 수량 |
|---|---|---|---|---|---|---|
| whisper-small | 54.7 | 49.0 | 32.0 | 86.0 | 98.0 | 94.0 |
| whisper-small+NumFT | 89.6 | 93.5 | 80.5 | 92.0 | 98.0 | 100.0 |
| whisper-large-v3-turbo | 83.1 | 82.5 | 71.5 | 100.0 | 100.0 | 98.0 |
| whisper-large-v3-turbo+NumFT | 94.7 | 96.5 | 89.5 | 98.0 | 100.0 | 100.0 |

전화번호·계좌번호 오답을 `analyze_errors.py`로 나눠 보면 (`results_dev/errors_*.md`) NumFT가 줄인 오류와 남은 오류가 다릅니다.

| whisper-large-v3-turbo 오류 (전화번호·계좌번호 400 발화) | NumFT 전 | NumFT 후 |
|---|---|---|
| 틀린 발화 | 92 | 28 |
| 숫자 묶음 경계에서 생긴 오류 | 62 | 8 |
| `1(일)`을 `2(이)`로 들음 | 23 | 1 |
| 같은 숫자가 연달아 나오는 자리에서 생긴 오류 | 41 | 15 |

- **줄어든 오류:** 숫자 묶음 경계에서 자리가 빠지는 오류와 `일`/`이` 혼동은 거의 사라졌습니다.
- **남은 오류:** 절반 이상이 같은 숫자가 연달아 나오는 자리입니다. 숫자를 하나 덜 쓰거나(`9227` → `927`, `5422` → `542`) 더 씁니다(`692692` → `6922692`).
- **같은 숫자 쌍이 여럿인 번호:** 같은 숫자 쌍이 2개 이상 든 번호에서 가장 많이 틀립니다. turbo+NumFT의 dev NEM은 계좌번호 78.4%(51 발화), 전화번호 90.0%(30 발화)입니다. 쌍이 0~1개인 번호는 각각 92~95%, 97~98%입니다. v1 학습 데이터에서는 이런 번호가 계좌번호의 25%, 전화번호의 16%로 자연스러운 비율 그대로였습니다.

#### NumFT v2 (dev 분석으로 바꾼 학습 데이터)

`build_train_text.py --v2 --seed 8`은 위 dev 분석만 근거로 학습 문장을 바꿉니다. 평가 세트의 오답은 보지 않았습니다. 학습 설정은 v1과 같습니다.

| | v1 | v2 |
|---|---|---|
| 전화번호 / 계좌번호 문장 | 600 / 600 | 1,200 / 1,500 |
| 금액 / 날짜·시간 / 고유어 수량 | 각 600 | 각 600 (그대로) |
| 같은 숫자 쌍이 2개 이상인 번호 | 전화 16%, 계좌 25% | 전화 48%, 계좌 60% (번호의 절반은 앞 숫자를 0.35 확률로 반복) |
| 번호 앞뒤 문장 틀 | 전화 6, 계좌 5 | 전화 14, 계좌 12 (평가·dev 문장 틀과 겹치지 않음) |

- **Colab 노트북:** `notebooks/K_NumASR_NumFTv2.ipynb`가 v2 데이터를 만들어 `+NumFTv2` 모델을 학습하고, dev 세트에서 v1과 비교합니다.
- **평가 세트:** dev에서 v1보다 나을 때만 한 번 돌립니다.

v2 학습은 합성 4,500 발화(제외된 음성 없음)와 FLEURS train으로 학습 5,339, 검증 280 발화입니다. Colab에서 small은 약 33분, turbo는 약 2시간 10분 걸렸습니다. dev 결과는 다음과 같습니다 (NEM %).

| 시스템 | 전체 | 전화번호 | 계좌번호 | 금액 | 전화번호 (쌍 2개 이상, 30) | 계좌번호 (쌍 2개 이상, 51) |
|---|---|---|---|---|---|---|
| whisper-small+NumFT | 89.6 | 93.5 | 80.5 | 92.0 | 86.7 | 68.6 |
| whisper-small+NumFTv2 | 90.0 | 92.5 | 83.0 | 88.0 | 93.3 | 76.5 |
| whisper-large-v3-turbo+NumFT | 94.7 | 96.5 | 89.5 | 98.0 | 90.0 | 78.4 |
| whisper-large-v3-turbo+NumFTv2 | 95.6 | 97.0 | 91.5 | 98.0 | 93.3 | 82.4 |

- **turbo:** v2가 dev 전체에서 5 발화 더 맞힙니다. v2만 맞힌 발화가 15개, v1만 맞힌 발화가 10개입니다. 차이는 같은 숫자 쌍이 여럿인 번호에서 주로 나왔습니다. 다만 발화 수가 적어 통계적으로 확실한 차이는 아닙니다 (부호 검정 p≈0.4).
- **small:** 거의 같습니다. v2만 맞힌 발화가 29개, v1만 맞힌 발화가 27개입니다. 계좌번호는 오르고 전화번호와 금액은 조금 내려갔습니다.
- **오류 종류가 바뀜:** turbo의 전화번호·계좌번호 오류에서 자릿수 누락은 18에서 9로 줄었습니다. 대신 숫자를 하나 더 쓰는 오류는 6에서 11로 늘었습니다. 반복 숫자 자리의 오류 수(15 → 17)는 줄지 않았습니다. 반복 숫자를 늘린 데이터로 숫자를 덜 빠뜨리게 됐지만, 대신 반복을 더 넣는 쪽으로 기울었습니다.
- **K-ITN:** small+NumFTv2가 `환불은`을 `한번은`으로 잘못 들은 6발화에서, K-ITN이 `한번`을 `1번`으로 바꿔 숫자가 하나 더 생깁니다.

```bash
python scripts/run_asr.py --model checkpoints/whisper-large-v3-turbo+NumFT --system whisper-large-v3-turbo+NumFT     --meta dev_data/synthetic/metadata.csv --out_dir predictions_dev
python scripts/evaluate.py --pred_dir predictions_dev --out_dir results_dev --gold dev_data/synthetic/numbers.jsonl
python scripts/analyze_errors.py --details results_dev/details/whisper-large-v3-turbo+NumFT.csv
```

## Results

Colab GPU에서 측정했습니다. Whisper와 wav2vec2는 greedy decoding(fp16), 비교 모델은 L4 GPU에서 각 패키지의 기본 디코딩 설정(Qwen3-ASR는 bf16)을 썼습니다. 단위는 %이고, 전체 NEM(값 기준) 순으로 정렬했습니다. NEM이 같으면 DER이 낮은 쪽이 위입니다. `Hellcat`은 다른 팀이 [PR #1](https://github.com/JinsooKim0118/K-NumASR/pull/1)로 제출하고 [PR #2](https://github.com/JinsooKim0118/K-NumASR/pull/2)로 갱신한 예측 파일(`predictions/Hellcat.*`)을 이 저장소의 채점기로 다시 채점한 결과입니다. 이 표에서 유일하게 두 모델을 합친 앙상블입니다. `+NumFT`는 숫자 파인튜닝한 모델입니다 (아래 "숫자 파인튜닝" 참고).

| rank | system | NEM | NEM_syn | NEM_fleurs | NEM_strict | ItemAcc | DER | CER | NEM_phone | NEM_account | NEM_amount | NEM_datetime | NEM_native |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Hellcat+K-ITN | 96.6 | 96.0 | 97.8 | 93.6 | 97.9 | 2.4 | 4.2 | 96.7 | 85.0 | 98.3 | 100.0 | 100.0 |
| 2 | Hellcat | 96.6 | 96.0 | 97.8 | 93.1 | 97.9 | 2.6 | 4.2 | 96.7 | 85.0 | 98.3 | 100.0 | 100.0 |
| 3 | whisper-large-v3-turbo+NumFTv2 | 95.6 | 97.0 | 92.6 | 93.1 | 96.9 | 2.4 | 4.4 | 98.3 | 88.3 | 98.3 | 100.0 | 100.0 |
| 4 | whisper-large-v3-turbo+NumFTv2+K-ITN | 95.6 | 97.0 | 92.6 | 92.9 | 96.9 | 2.4 | 4.4 | 98.3 | 88.3 | 98.3 | 100.0 | 100.0 |
| 5 | whisper-large-v3-turbo+NumFT | 95.2 | 95.0 | 95.6 | 93.1 | 96.6 | 1.9 | 4.3 | 95.0 | 81.7 | 98.3 | 100.0 | 100.0 |
| 6 | whisper-large-v3-turbo+NumFT+K-ITN | 95.2 | 95.0 | 95.6 | 92.4 | 96.6 | 2.4 | 4.4 | 95.0 | 81.7 | 98.3 | 100.0 | 100.0 |
| 7 | whisper-small+NumFT | 92.7 | 93.7 | 90.4 | 89.0 | 95.2 | 3.3 | 6.7 | 93.3 | 85.0 | 95.0 | 95.0 | 100.0 |
| 8 | whisper-small+NumFT+K-ITN | 92.7 | 93.7 | 90.4 | 89.4 | 95.2 | 3.4 | 6.8 | 93.3 | 85.0 | 95.0 | 95.0 | 100.0 |
| 9 | whisper-small+NumFTv2 | 91.5 | 92.7 | 89.0 | 88.1 | 94.5 | 3.9 | 6.9 | 91.7 | 80.0 | 96.7 | 95.0 | 100.0 |
| 10 | whisper-small+NumFTv2+K-ITN | 91.5 | 92.7 | 89.0 | 87.8 | 94.5 | 4.0 | 6.9 | 91.7 | 80.0 | 96.7 | 95.0 | 100.0 |
| 11 | whisper-large-v3-turbo+NumPrompt+K-ITN | 91.1 | 88.7 | 96.3 | 85.1 | 93.7 | 4.8 | 4.9 | 71.7 | 76.7 | 98.3 | 98.3 | 98.3 |
| 12 | whisper-large-v3-turbo+NumPrompt | 91.1 | 88.7 | 96.3 | 72.0 | 93.7 | 12.2 | 6.9 | 71.7 | 76.7 | 98.3 | 98.3 | 98.3 |
| 13 | whisper-large-v3+K-ITN | 90.6 | 87.3 | 97.8 | 83.9 | 93.4 | 4.9 | 4.9 | 81.7 | 61.7 | 96.7 | 96.7 | 100.0 |
| 14 | whisper-large-v3 | 90.6 | 87.3 | 97.8 | 64.7 | 93.4 | 14.3 | 7.4 | 81.7 | 61.7 | 96.7 | 96.7 | 100.0 |
| 15 | whisper-large-v3-turbo+K-ITN | 90.4 | 88.0 | 95.6 | 83.7 | 93.2 | 5.3 | 5.1 | 68.3 | 75.0 | 98.3 | 98.3 | 100.0 |
| 16 | whisper-large-v3-turbo | 90.4 | 88.0 | 95.6 | 67.9 | 93.2 | 13.9 | 7.4 | 68.3 | 75.0 | 98.3 | 98.3 | 100.0 |
| 17 | qwen3-asr-1.7b+K-ITN | 88.8 | 85.0 | 97.1 | 80.5 | 92.1 | 6.0 | 5.0 | 63.3 | 65.0 | 100.0 | 100.0 | 96.7 |
| 18 | qwen3-asr-1.7b | 87.8 | 83.7 | 97.1 | 34.2 | 91.5 | 61.2 | 18.4 | 63.3 | 65.0 | 100.0 | 100.0 | 90.0 |
| 19 | whisper-medium+K-ITN | 86.7 | 81.0 | 99.3 | 82.8 | 90.2 | 5.0 | 5.3 | 60.0 | 53.3 | 95.0 | 98.3 | 98.3 |
| 20 | whisper-medium | 86.7 | 81.0 | 99.3 | 73.4 | 90.2 | 10.0 | 6.7 | 60.0 | 53.3 | 95.0 | 98.3 | 98.3 |
| 21 | qwen3-asr-1.7b+NumPrompt+K-ITN | 83.9 | 78.3 | 96.3 | 74.5 | 88.7 | 31.7 | 13.4 | 45.0 | 60.0 | 100.0 | 96.7 | 90.0 |
| 22 | qwen3-asr-1.7b+NumPrompt | 83.0 | 77.0 | 96.3 | 25.7 | 88.1 | 86.0 | 26.6 | 45.0 | 60.0 | 100.0 | 96.7 | 83.3 |
| 23 | sensevoice-small+K-ITN | 78.0 | 74.3 | 86.0 | 69.5 | 83.4 | 9.8 | 8.4 | 78.3 | 55.0 | 61.7 | 95.0 | 81.7 |
| 24 | sensevoice-small | 78.0 | 74.3 | 86.0 | 54.1 | 83.3 | 20.8 | 11.2 | 78.3 | 55.0 | 61.7 | 95.0 | 81.7 |
| 25 | sensevoice-small+ModelITN | 77.3 | 73.0 | 86.8 | 54.1 | 83.0 | 20.6 | 11.1 | 75.0 | 53.3 | 58.3 | 95.0 | 83.3 |
| 26 | sensevoice-small+ModelITN+K-ITN | 77.1 | 73.0 | 86.0 | 69.3 | 83.3 | 9.3 | 8.3 | 75.0 | 53.3 | 58.3 | 95.0 | 83.3 |
| 27 | qwen3-asr-0.6b+K-ITN | 75.7 | 68.3 | 91.9 | 66.3 | 83.0 | 15.1 | 7.7 | 33.3 | 31.7 | 96.7 | 96.7 | 83.3 |
| 28 | qwen3-asr-0.6b | 75.2 | 67.7 | 91.9 | 23.6 | 82.6 | 76.7 | 22.4 | 33.3 | 31.7 | 96.7 | 96.7 | 80.0 |
| 29 | whisper-small+K-ITN | 74.1 | 67.3 | 89.0 | 70.0 | 82.5 | 9.0 | 7.9 | 41.7 | 35.0 | 86.7 | 81.7 | 91.7 |
| 30 | whisper-small | 74.1 | 67.3 | 89.0 | 59.9 | 82.5 | 13.4 | 9.3 | 41.7 | 35.0 | 86.7 | 81.7 | 91.7 |
| 31 | whisper-small+NumPrompt+K-ITN | 72.0 | 65.7 | 86.0 | 69.3 | 81.5 | 11.3 | 9.4 | 36.7 | 21.7 | 83.3 | 90.0 | 96.7 |
| 32 | omniasr-llm-1b+K-ITN | 71.8 | 67.7 | 80.9 | 60.8 | 81.4 | 14.0 | 9.1 | 56.7 | 43.3 | 91.7 | 81.7 | 65.0 |
| 33 | whisper-small+NumPrompt | 71.8 | 65.3 | 86.0 | 61.2 | 81.4 | 14.7 | 10.5 | 36.7 | 21.7 | 81.7 | 90.0 | 96.7 |
| 34 | omniasr-llm-1b | 71.8 | 67.7 | 80.9 | 39.7 | 81.4 | 25.5 | 12.3 | 56.7 | 43.3 | 91.7 | 81.7 | 65.0 |
| 35 | seamless-m4t-v2+K-ITN | 61.9 | 50.3 | 87.5 | 54.1 | 70.6 | 29.3 | 26.0 | 35.0 | 11.7 | 58.3 | 85.0 | 61.7 |
| 36 | seamless-m4t-v2 | 61.9 | 50.3 | 87.5 | 39.4 | 70.1 | 43.6 | 29.6 | 35.0 | 11.7 | 58.3 | 85.0 | 61.7 |
| 37 | wav2vec2-xlsr-ko+K-ITN | 55.3 | 49.0 | 69.1 | 43.1 | 66.6 | 43.5 | 25.4 | 1.7 | 3.3 | 86.7 | 91.7 | 61.7 |
| 38 | wav2vec2-xlsr-ko | 55.3 | 49.0 | 69.1 | 0.0 | 67.0 | 100.0 | 39.2 | 1.7 | 3.3 | 86.7 | 91.7 | 61.7 |
| 39 | whisper-base+K-ITN | 50.5 | 40.0 | 73.5 | 48.6 | 66.4 | 39.1 | 20.9 | 10.0 | 0.0 | 75.0 | 56.7 | 58.3 |
| 40 | whisper-base | 50.5 | 40.0 | 73.5 | 38.5 | 66.2 | 44.2 | 22.4 | 10.0 | 1.7 | 73.3 | 56.7 | 58.3 |
| 41 | omniasr-ctc-1b+K-ITN | 42.9 | 34.3 | 61.8 | 29.4 | 60.9 | 26.6 | 15.1 | 38.3 | 36.7 | 16.7 | 41.7 | 38.3 |
| 42 | omniasr-ctc-1b | 42.9 | 34.3 | 61.8 | 19.3 | 60.9 | 35.5 | 17.7 | 38.3 | 36.7 | 16.7 | 41.7 | 38.3 |
| 43 | whisper-tiny+K-ITN | 30.3 | 22.3 | 47.8 | 29.4 | 51.1 | 55.6 | 29.0 | 3.3 | 0.0 | 51.7 | 26.7 | 30.0 |
| 44 | whisper-tiny | 30.3 | 22.3 | 47.8 | 20.6 | 51.1 | 65.2 | 31.6 | 3.3 | 0.0 | 51.7 | 26.7 | 30.0 |

- Whisper와 wav2vec2는 시스템과 그 `+K-ITN` 변형의 NEM이 거의 같습니다 (turbo+NumPrompt 91.1 / 91.1, large-v3 90.6 / 90.6, small+NumPrompt만 71.8 → 72.0). K-ITN은 값을 바꾸지 않고 표기만 바꾸며, 그 효과는 NEM_strict에서 드러납니다 (turbo 67.9 → 83.7, large-v3 64.7 → 83.9, wav2vec2 0.0 → 43.1).
- 비교 모델 중에서는 Qwen3-ASR 1.7B가 가장 높습니다 (NEM 87.8, FLEURS 97.1로 large-v3의 97.8과 비슷). 다만 숫자를 한글로 쓰는 경우가 많아 NEM_strict는 34.2이고, K-ITN을 붙이면 80.5가 됩니다. Qwen3-ASR 계열은 비교한 시스템 중 K-ITN의 NEM_strict 개선 폭이 가장 큽니다 (+42.7 ~ +48.8%p).
- Qwen3-ASR는 K-ITN으로 NEM 자체도 오릅니다 (1.7B 87.8 → 88.8). `스무여덟 개`(스물여덟의 비표준 표기), `삼십 세 살`(한자어와 고유어 혼용)처럼 채점기가 인정하지 않는 표기를 K-ITN이 숫자(`28개`, `33살`)로 바꾸기 때문입니다.
- NumPrompt는 Whisper large-v3-turbo에서는 NEM을 올렸지만 (90.4 → 91.1) Whisper small (74.1 → 71.8)과 Qwen3-ASR 1.7B (87.8 → 83.0)에서는 낮춥니다. Qwen은 전화번호 (63.3 → 45.0)와 고유어 수량 (90.0 → 83.3)이 떨어졌습니다. SenseVoice의 내장 ITN(`+ModelITN`)도 NEM을 올리지 못했습니다 (78.0 → 77.3).
- Omnilingual ASR LLM과 SeamlessM4T는 FLEURS(80.9, 87.5)보다 합성 세트(67.7, 50.3)에서 크게 떨어집니다. SeamlessM4T는 계좌번호(11.7)와 금액(58.3), Omnilingual CTC는 금액(16.7)에서 특히 약합니다.
- 전체 NEM 1위는 외부 제출 `Hellcat`입니다 (96.6, 아래 참고). 이 저장소의 시스템 중에서는 `whisper-large-v3-turbo+NumFTv2`가 가장 높습니다 (95.6). 다만 v2는 합성 세트만 오르고 실제 음성인 FLEURS는 내려갔습니다. 아래 "NumFT v2: 합성은 오르고 실제 음성은 내려갔다"를 참고하세요. 이 점을 고려하면 균형이 더 좋은 시스템은 v1인 `whisper-large-v3-turbo+NumFT`입니다 (NEM 95.2).
- v1 `whisper-large-v3-turbo+NumFT`의 결과는 다음과 같습니다 (NEM 95.2).
  - 같은 모델의 파인튜닝 전(90.4)보다 합성 세트가 올랐고(88.0 → 95.0), 실제 음성인 FLEURS는 떨어지지 않았습니다(95.6 → 95.6).
  - 학습 음성(다국어 음성 7종)과 평가 음성(ko-KR 음성 3종)은 서로 다릅니다.
  - 가장 크게 오른 것은 전화번호(68.3 → 95.0)입니다.
  - 숫자를 처음부터 아라비아 숫자로 써서 NumPrompt나 K-ITN 없이도 NEM_strict가 93.1입니다 (파인튜닝 전 67.9).
- `whisper-small+NumFT`는 가장 많이 오른 시스템입니다 (NEM 74.1 → 92.7).
  - 합성 세트는 67.3 → 93.7, FLEURS는 89.0 → 90.4로 올랐습니다.
  - 파인튜닝하지 않은 whisper-large-v3(90.6)보다 높습니다.
  - 계좌번호는 85.0으로 turbo+NumFT(81.7)보다도 높습니다. 다만 dev 세트에서는 turbo+NumFT가 높습니다(80.5 대 89.5).
  - FLEURS는 large-v3 계열(95.6~97.8)보다 낮아서, 일반 문장 인식은 여전히 큰 모델이 낫습니다.
- NumFT 모델에서는 K-ITN이 NEM_strict를 오히려 낮춥니다 (turbo 93.1 → 92.4). 모델이 FLEURS 정답처럼 `4만 명`, `다섯 번째`로 쓰는데 K-ITN이 이를 `40000명`, `5번째`로 바꾸기 때문입니다. 값은 같아 NEM은 그대로입니다. 파인튜닝으로 숫자 표기를 직접 배우면 후처리의 역할은 작아집니다.
- 외부 제출 `Hellcat`은 NEM 96.6으로 전체 1위입니다. 아래 방법과 학습 데이터는 제출 팀의 설명이며, 이 저장소에서 검증하지 않았습니다.
  - **방법:** 미세조정한 Qwen3-ASR-1.7B와 whisper-large-v3-turbo를 재생 속도 5가지(0.9~1.1배)로 돌려, 발화마다 전사 10개를 글자 단위 다수결로 합칩니다. 두 모델 모두 자체 합성 음성과 FLEURS train으로 학습했고, whisper는 이 저장소의 `train_whisper.py`로 학습했습니다. 투표 설정은 dev 세트에서 골랐다고 합니다.
  - **처음 제출(PR #1, Qwen 단독)과 비교:** NEM 94.7 → 96.6, 틀린 발화 23개 → 15개입니다. 출력이 바뀐 70발화 중 52개가 FLEURS이고, FLEURS가 95.6 → 97.8로 올랐습니다.
  - **이 저장소의 최고 시스템과 비교:** FLEURS는 Hellcat이 높고(97.8 대 turbo+NumFTv2 92.6, v1 95.6), 합성 세트(96.0 대 97.0), 전화번호(96.7 대 98.3), 계좌번호(85.0 대 88.3)는 turbo+NumFTv2가 높습니다.
  - **dev 세트와의 관계:** 제출 팀이 밝힌 dev NEM은 94.9로 turbo+NumFTv2(95.6)보다 낮지만, 평가 세트에서는 순서가 바뀌었습니다. 차이는 대부분 FLEURS에서 나며, 합성 음성만 있는 dev 세트로는 실제 음성 성능을 가늠하기 어렵다는 점(아래 NumFT v2)과 같은 이야기입니다.
  - **조건 차이:** 두 모델과 속도 5가지를 합쳐 발화마다 추론을 10번 합니다. 다른 시스템은 모두 단일 모델, 1번 추론입니다.
- **NumFT v2: 합성은 오르고 실제 음성은 내려갔다.** 평가 세트는 dev에서 v1보다 나은 것을 확인한 뒤 한 번 돌렸습니다.

  | 시스템 | NEM | 합성 | FLEURS | 전화번호 | 계좌번호 |
  |---|---|---|---|---|---|
  | turbo+NumFT (v1) | 95.2 | 95.0 | 95.6 | 95.0 | 81.7 |
  | turbo+NumFTv2 | 95.6 | 97.0 | 92.6 | 98.3 | 88.3 |
  | small+NumFT (v1) | 92.7 | 93.7 | 90.4 | 93.3 | 85.0 |
  | small+NumFTv2 | 91.5 | 92.7 | 89.0 | 91.7 | 80.0 |

  - **turbo 합성 세트:** v2만 맞힌 발화가 9개, v1만 맞힌 발화가 3개입니다. dev에서처럼 전화번호(95.0 → 98.3)와 계좌번호(81.7 → 88.3)가 올랐습니다.
  - **turbo FLEURS:** v1만 맞힌 발화가 4개, v2만 맞힌 발화는 0개입니다.
    - `사천팔백구십이`를 `48,920`으로 씁니다. dev에서 늘어난 "숫자 하나 더 쓰기" 오류와 같은 종류입니다.
    - 숫자가 아닌 말도 틀립니다(`2년` → `인연`, `5달러` → `옷달러`).
  - **원인으로 보이는 것:** v2는 합성 문장을 1.5배로 늘렸습니다. 그래서 학습 데이터에서 실제 음성(FLEURS train)의 비중이 27%에서 20%로 줄었습니다.
  - **dev 세트의 한계:** dev 세트는 합성 음성뿐이라 이 하락을 미리 잡지 못했습니다. 다음 학습 데이터를 고를 때는 dev에도 실제 음성이 있어야 합니다.
  - **small:** v2가 평가 세트 전체에서 v1보다 낮습니다 (92.7 → 91.5).
- 남은 오류는 대부분 전화번호와 계좌번호에서 자릿수가 빠지거나 바뀐 경우입니다. 파인튜닝하지 않은 최고 시스템(turbo+NumPrompt)은 phone 71.7, account 76.7이고, NumFT 후에도 계좌번호는 81.7입니다. turbo+NumFT의 오류 21개 중 14개가 전화번호·계좌번호(계좌번호 11개)입니다. 나머지는 FLEURS 2문장(3명이 읽어 6발화)과 금액 1개입니다. 전화번호·계좌번호에서는 마지막 자리 `일`을 조사 `에`로 듣는 경우(`1141 맞나요` → `114에 맞나요`)와 숫자 하나가 끼거나 빠지는 경우가 많습니다. 표기 문제가 아니라 실제 인식 오류입니다. dev 세트 분석에서는 같은 숫자가 연달아 나오는 자리의 오류가 가장 많았습니다 (위 "dev 세트" 참고).

### 직접 녹음 세트 (50문장, 실제 목소리)

사람이 휴대폰으로 직접 녹음한 50문장(`data/recorded/`, 화자 1명)에 주요 시스템을 돌렸습니다. 평가 전용이라 학습, 설정 선택, K-ITN 규칙 수정에는 쓰지 않았습니다. 결과는 `results_recorded/`에 있고, `notebooks/K_NumASR_Recorded.ipynb`로 재현합니다. 1문장이 2%p라 작은 차이는 의미가 크지 않습니다.

| 시스템 | 녹음 NEM | 전화번호 | 계좌번호 | 금액 | 날짜·시간 | 고유어 | 평가 세트 NEM | 평가 세트 FLEURS |
|---|---|---|---|---|---|---|---|---|
| qwen3-asr-1.7b | 96.0 | 100 | 80 | 100 | 100 | 100 | 87.8 | 97.1 |
| whisper-large-v3-turbo+NumFT | 94.0 | 100 | 80 | 100 | 100 | 90 | 95.2 | 95.6 |
| qwen3-asr-1.7b+NumPrompt | 90.0 | 80 | 70 | 100 | 100 | 100 | 83.0 | 96.3 |
| whisper-small+NumFT | 86.0 | 90 | 60 | 100 | 100 | 80 | 92.7 | 90.4 |
| whisper-large-v3-turbo+NumPrompt | 86.0 | 90 | 50 | 90 | 100 | 100 | 91.1 | 96.3 |
| whisper-large-v3-turbo | 86.0 | 90 | 60 | 90 | 90 | 100 | 90.4 | 95.6 |
| whisper-large-v3 | 86.0 | 100 | 50 | 100 | 80 | 100 | 90.6 | 97.8 |
| whisper-small+NumFTv2 | 82.0 | 70 | 60 | 100 | 100 | 80 | 91.5 | 89.0 |
| whisper-small | 76.0 | 80 | 30 | 90 | 100 | 80 | 74.1 | 89.0 |
| sensevoice-small | 76.0 | 100 | 60 | 70 | 70 | 80 | 78.0 | 86.0 |

- **NumFT의 효과는 실제 목소리에서도 남습니다.** turbo 86.0 → 94.0, small 76.0 → 86.0입니다. 숫자를 처음부터 아라비아 숫자로 쓰기 때문에 NEM_strict도 높습니다 (turbo+NumFT 96.0, 파인튜닝 전 26.0).
- **녹음 세트 1위는 파인튜닝하지 않은 Qwen3-ASR 1.7B입니다 (96.0).** 평가 세트 전체 NEM(87.8)보다 FLEURS(97.1)와 순서가 더 비슷합니다. 실제 사람 음성에서는 기본 모델의 일반 인식 능력이 크게 작용합니다. 다만 숫자를 한글로 쓰는 경우가 많아 NEM_strict는 28.0입니다.
- **small은 v2가 v1보다 낮습니다 (86.0 → 82.0).** 평가 세트 FLEURS와 같은 방향입니다. turbo+NumFTv2는 Drive에 모델 파일이 남아 있지 않아 녹음 세트에 돌리지 못했습니다.
- **K-ITN이 실제 음성에서는 값을 바꿉니다.** 평가 세트에서는 K-ITN이 NEM을 낮춘 시스템이 없었지만, 녹음 세트에서는 6개 시스템에서 2~4점 낮아집니다 (Qwen3-ASR 96.0 → 92.0, turbo 86.0 → 82.0). 숫자 뒤의 조사 `이`를 숫자 `2`로 바꾸는 경우입니다 (`육월 구일이야` → `6월 912야`, `…육 사 이에요` → `…4 2에요`). 평가 전용 세트라 K-ITN은 고치지 않고 기록만 합니다. NEM_strict는 여전히 크게 오릅니다 (Qwen3-ASR 28.0 → 84.0).
- **모든 시스템이 틀린 문장은 하나입니다.** `rec_account_06`(`620-…`)을 10개 시스템 모두 `602`로 받아썼습니다. 녹음에서 숫자를 바꿔 읽었을 가능성이 있어 확인이 필요합니다.
- **채점기 수정:** 이 세트에서 `세 줄`, `여섯 병`이 값이 맞는데도 오답으로 처리되는 것을 발견해, 채점기의 단위 목록에 `줄`과 `병`을 넣었습니다. 평가 세트와 dev 세트의 점수는 바뀌지 않습니다.

### K-ITN 수정 이력

값 기준 평가를 도입하면서 K-ITN이 원래 맞던 출력의 값을 바꾸는 경우를 찾아 고쳤습니다. 수정 전에는 전체 예측 중 54개 발화에서 K-ITN이 맞던 숫자를 망가뜨렸고, 수정 후에는 0개입니다 (검토한 예외 3개 제외).

| 문제 | 수정 전 | 수정 후 |
|---|---|---|
| 아라비아 숫자 뒤 `만`으로 시작하는 단어를 단위로 오인 | `5347 만나요` → `53470000나요` | 그대로 둠 |
| 아라비아 숫자를 다시 계산하며 앞자리 0 삭제 | `051948214일` → `51948214일` | 그대로 둠 |
| 띄어 쓴 고유어 수사를 반만 변환 | `열 다섯 개` → `열 5개` | `15개` |
| 숫자 바로 뒤의 고유어를 별도 수로 변환 | `3세 개` → `33개` | 그대로 둠 |

비교 모델(Qwen3-ASR, SenseVoice, Omnilingual ASR, SeamlessM4T)을 추가하자 Whisper에서는 보이지 않던 출력 형태가 나왔고, 같은 테스트가 새 패턴을 잡아냈습니다. 규칙을 추가해 고쳤으며 기존 시스템의 값 기준 점수(NEM, NEM_strict, ItemAcc)는 바뀌지 않았습니다(이미 틀린 발화 몇 개의 표기가 원래대로 남아 DER/CER만 0.1%p 이내로 변함).

| 문제 | 수정 전 | 수정 후 |
|---|---|---|
| 전화번호 뒤 `만`을 단위로 곱함 | `01058813998 만 나요` → `10588139980000 나요` | 그대로 둠 (만/억/조 앞 아라비아 숫자는 4자리까지) |
| 하이픈으로 이어진 번호 뒤 `만`을 단위로 곱함 | `0100460-2883 만요?` → `0100460-28830000요?` | 그대로 둠 (하이픈 뒤 숫자 묶음은 번호의 일부) |
| 단어에 붙은 숫자 뒤 `만`을 단독 10000으로 변환 | `인구는4 만 명` → `인구는4 10000명` | 그대로 둠 |
| 아라비아 숫자와 한글 숫자가 섞인 표기를 중간에서 끊음 | `8백7십육만 8천 원` → `8007십육만 8000 원`, `5십 육까지` → `50 육까지` | `8768000원`, `56까지` |
| 단위 순서가 맞지 않는 표기를 합산 | `십 십삼 분` → `23분` | 그대로 둠 (단위는 큰 것에서 작은 것 순서만 허용) |
| 읽지 못한 십의 자리 뒤 일의 자리만 변환 | `오래쉰 두 살` → `오래쉰 2살` | 그대로 둠 |

같은 과정에서 채점기도 하나 고쳤습니다. `십일일`(11일)의 앞부분 `십`만 보고 10일로 인정하던 것을, 한글 숫자 뒤에 한글 숫자와 단위가 바로 이어지면 수가 끝나지 않은 것으로 보게 했습니다. 기존 시스템 점수에는 영향이 없습니다.

규칙을 추가하거나 고칠 때는 `tests/test_itn.py`에 사례를 넣고 실행합니다. 이 테스트는 `predictions/`의 모든 예측에 K-ITN을 적용해, 예측이 원래 맞힌 정답 숫자를 K-ITN이 하나라도 잃으면 실패합니다.

중간평가 결과와의 비교(같은 시스템의 점수 변화, 변화 원인의 단계별 분해, 이후 추가한 시스템)는 `results/midterm_vs_final.md`에 있고, `scripts/compare_midterm.py`가 만듭니다. 중간평가 리더보드 원본은 `results/midterm/`에 보관했습니다.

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
# 숫자 파인튜닝 (GPU 권장)
python scripts/build_train_text.py
python scripts/synthesize_tts.py --meta train_data/synthetic/metadata.csv --train
python scripts/build_fleurs_subset.py --train --splits train --out train_data/fleurs_train
python scripts/train_whisper.py --model openai/whisper-small --out checkpoints/whisper-small+NumFT
python scripts/run_asr.py --model checkpoints/whisper-small+NumFT --system whisper-small+NumFT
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
