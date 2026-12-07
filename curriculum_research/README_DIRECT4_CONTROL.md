# Direct-4 통제 실험 — 실행과 검증

실제 100만 스텝 실험은 실행하지 않았습니다. Direct-4 연구 모델이나 성능 결과는 아직 없습니다.
기존 학습 코드는 수정하지 않았고, `lab.train.train`과 `lab.engine.Engine`을 그대로 사용합니다.
기존 Direct-10/Curriculum-10의 가중치를 초기 모델로 불러오는 기능은 제공하지 않습니다.

## 기준 설정과 비교

기준은 프로젝트 `config.yaml`과 기존 여섯 run의 `checkpoints/latest.pt`입니다.
각 체크포인트의 실제 step=1,000,000, config, method/seed, 행동 순서, 환경/학습 소스
식별값을 대조했습니다. 현재 설정 파일과 저장된 설정이 다르면 실행을 거부합니다.

| 항목 | Direct-10 기준 | Direct-4 |
|---|---|---|
| 알고리즘 | 기본 DQN, target max Q | 동일 |
| 샘플링 깊이 | 에피소드마다 균등 1~10 | 에피소드마다 균등 1~4 |
| 학습 중 최대 깊이 변경 | 없음 | 없음 |
| 상태 | 54스티커, 6색, 324차원 원핫 | 동일 |
| 행동 | U,U',D,D',L,L',R,R',F,F',B,B'의 12개 | 동일 |
| 네트워크 | 324→256→256→12, 은닉 ReLU | 동일 |
| learning rate / gamma | 0.0001 / 0.99 | 동일 |
| batch / replay capacity | 128 / 100,000 | 동일 |
| warm-up / 학습 빈도 | 1,000스텝 / 4스텝마다 | 동일 |
| target 복사 | 1,000스텝마다 | 동일 |
| optimizer / loss | Adam / SmoothL1 | 동일 |
| gradient clipping | L2 norm 10 | 동일 |
| epsilon | 1.0→0.05, 전역 150,000스텝 선형 감소 | 동일 |
| 학습 에피소드 행동 한도 | 30 | 동일 |
| reward | 완성 +1, 미완성 회전 -0.01 | 동일 |
| scramble | 직전 역회전 금지, 동일 행동 3연속 금지 | 동일 |
| 해결 중 행동 제한 | 없음 | 동일 |
| 초기 완성 상태 | 같은 깊이에서 재추첨 | 동일 |
| 총 환경 스텝 / 시드 | 1,000,000 / 22,42,123 | 동일 |
| checkpoint / 개발 평가 간격 | 100,000스텝 | 동일 |
| 고정 개발/테스트 seed | 800001 / 900001 | 동일 |
| 평가 | 1~15회, Greedy, 최대100행동 | 동일 |
| device / threads / deterministic | CPU / 2 / true | 동일 |

실제로 바뀌는 학습 동작은 깊이 샘플링의 상한입니다. 설정 파일에서는 추가로
`experiment`(이름), `experiments_root`(저장 위치), `curriculum_stages`가 다릅니다.
마지막 항목은 기존 설정 검증기가 최종 깊이를 일치시키도록 요구하여 넣은 단일 단계
`[{max_depth: 4, steps: 1000000}]`입니다. Direct 모드에서는 이 항목을 참조하지 않습니다.
따라서 커리큘럼 전환을 추가한 것이 아닙니다. 원래 lab 검증기를 수정하지 않았습니다.
모든 설정 차이는 `direct4_control_manifest.json`에 명시됩니다.

## 실행 위치와 준비

기존 실험 때 사용한 Python 환경에서 PowerShell을 열고:

```powershell
cd 'C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research'
python -c "import torch,numpy,yaml,tensorboard,matplotlib,scipy; print(torch.__version__)"
```

실험 시작 전 검증(학습하지 않음):

```powershell
python -m direct4_control.prepare
python -m direct4_control.verify --output analyses_direct4/preflight_002.json
```

준비 도구는 기존 평가셋을 재생성하지 않습니다. 원본 개발/테스트 JSON을 새 저장 루트로
바이트 단위 복사한 뒤 SHA256과 상태의 생성 규칙을 검사합니다. 같은 복사본이면 재사용하고,
내용이 다르면 덮어쓰지 않고 중단합니다. 학습 명령도 이 준비 확인을 자동으로 수행합니다.
테스트셋 식별값은 다음 값으로 고정합니다.

`7a517c1196d1bd83e465ccd272ef33c00285c40ce4d41ec62bdcd1c7c0588c3f`

개발셋: 908개. 테스트셋: walk 13,126개 + 별도 BFS shell 1,194개 = 14,320개.
개발셋과 테스트셋은 섞지 않습니다. 모델 선택에는 개발셋만 사용합니다.

## 사용자가 실행할 실제 학습

아래 명령은 각각 독립적입니다. 지금 작업에서는 실행하지 않았습니다.

```powershell
python -m direct4_control.train --seed 22
```

```powershell
python -m direct4_control.train --seed 42
```

```powershell
python -m direct4_control.train --seed 123
```

각 run은 새 Engine을 만들어 step=0, 빈 replay/optimizer, epsilon=1에서 시작합니다.
같은 시드는 기존 Direct-10의 최초 난수 초기화와 같도록 짝지었습니다. 이는 저장된
학습 가중치를 가져오는 것과 다릅니다. 세 시드의 초기 가중치는 서로 다릅니다.
이미 같은 seed의 run이 있으면 신규 학습 명령은 거부합니다. 같은 seed를 두 프로세스로
동시에 실행하지 마세요. `lab.sweep`은 Curriculum도 실행하므로 이번 실험에는 사용하지 않습니다.

## 중단 및 재개

정상 중단은 Ctrl+C 한 번으로 요청합니다. 진행 중인 transition/평가를 마친 다음
latest.pt를 저장합니다. 창 강제 종료/전원 종료 시에는 마지막으로 저장된 시점까지만 복구됩니다.

```powershell
python -m direct4_control.train --seed 22 --resume experiments_direct4_matched/direct/seed_22/checkpoints/latest.pt
python -m direct4_control.train --seed 42 --resume experiments_direct4_matched/direct/seed_42/checkpoints/latest.pt
python -m direct4_control.train --seed 123 --resume experiments_direct4_matched/direct/seed_123/checkpoints/latest.pt
```

재개는 해당 seed의 Direct-4 체크포인트만 허용합니다. 기존 Direct-10/Curriculum 경로,
다른 시드, 다른 설정/소스는 거부합니다. 완료한 100만 모델에는 재개할 예산이 없습니다.
더 나중 archive가 있을 때 과거 archive에서 재개하는 것도 원래 코드가 거부합니다.
새 로그 session을 추가하며 기존 session을 지우지 않습니다.

checkpoint는 online/target/optimizer/replay, global step, epsilon 스케줄과 다음 epsilon,
진행 중 에피소드, 각 RNG를 보존합니다. 10만~100만 archive는 동일 간격으로 저장됩니다.
latest.pt와 status.json은 해당 새 run의 진행 상태 파일로 갱신되며 archive는 덮어쓰지 않습니다.

## 저장 위치

```text
experiments_direct4_matched/
  direct4_control_manifest.json       # 원본 기준, 모든 차이, 코드/설정 식별값
  evaluation/fixed_eval_states/
    development.json                 # 원본과 byte-identical
    test.json                        # 원본과 byte-identical
  direct/
    seed_22/                         # 실제 학습을 시작하면 생성
      config.yaml
      manifest.json                  # 초기 가중치 해시, 라이브러리 버전
      status.json
      checkpoints/latest.pt
      checkpoints/step_100000.pt ... step_1000000.pt
      logs/session_000/episodes.csv
      logs/session_000/progress.csv
      tensorboard/session_000/
      development/step_0.json ... step_1000000.json
    seed_42/
    seed_123/
```

기존 `experiments/`와 별개입니다. 이번 준비로는 실제 seed별 연구 run을 생성하지 않습니다.

## 학습 후 평가

기본은 30개(3시드×10시점)가 모두 있어야 진행합니다. 없으면 누락 목록을 출력하고 중단합니다.

```powershell
python -m direct4_control.evaluate --split development --output analyses_direct4/development_001
python -m direct4_control.evaluate --split test --output analyses_direct4/test_001
```

기본 평가는 원래 단일 상태 Greedy와 동일한 scalar policy를 캐시하여 실제 모든 행동을
시뮬레이션합니다. 학습/탐험/탐색/행동 마스크는 없습니다. 가중치 및 checkpoint 파일 해시를
평가 전후 확인합니다. 기존 배치 평가를 원하면 `--backend batch`를 명시할 수 있고,
근접 Q는 scalar로 재확인하며 각 모델에 고정 scalar trajectory 교차 검사도 적용합니다.

훈련 중 일부 모델만 명시적으로 진단할 때는 `--allow-partial`을 사용합니다.
평가 출력 경로가 이미 있으면 덮어쓰지 않습니다. 재실행에는 `_002`처럼 새 번호를 사용하세요.
중간 테스트 평가도 미리 정한 시점의 사후 안정성 분석이며, 테스트 최고 모델을 선택하지 않습니다.

## 세 방법의 CSV 및 PPT 그래프

```powershell
python -m direct4_control.compare --direct4 analyses_direct4/test_001 --output analyses_direct4/comparison_001
```

기존 검증 완료 자료인 아래 두 폴더의 60개 측정 결과를 재사용합니다.

- `checkpoint_analysis_runs/verified_001/even_001`
- `checkpoint_analysis_runs/verified_001/odd_001`

같은 테스트셋/100행동/학습 소스인지 검사하고, 각 관측값이 가리키는 체크포인트 파일의
해시도 확인합니다. 다른 위치의 기존 분석을 사용한다면 `--references 폴더1 폴더2`를 명시합니다.
기존 참조는 테스트 평가이므로 개발 평가를 섞어 비교하지 않습니다.

출력 CSV:

- `per_seed_depth_metrics.csv`: 성공률/성공 회전 수/재방문/역회전/timeout 및 모델/평가셋 식별값.
- `per_seed_overall.csv`: depth macro와 case micro, 공통1~4/5~15, 각 모델 학습 범위 안팎.
- `mean_std_ci_by_depth.csv`, `overall_mean_std_ci.csv`: 시드 평균/표본 표준편차/95% t 구간.
- `late_per_seed_changes.csv`: 60만·80만에서100만까지의 대응 시드 성능 변화.
- `paired_seed_differences.csv`, `paired_seed_difference_ci.csv`: 같은 시드의 방법 간 차이.
- `observed_grid_stability.csv`: 실측 격자의 변동과 최대 인접 하락; 미관측 시점을 보간하지 않음.
- `provenance.json`: 설정, 기준 모델, 누락, 조건, 각 관측 파일, 해석 제한.

출력 PNG (PPT용, 6개):

1. `01_direct4_learning_depths_mean_std.png`: 1/2/4/6/8/10회 깊이의 학습 시점별 성능.
2. `02_direct4_vs_direct10_process.png`: Direct 두 조건의 같은 시점·깊이 비교.
3. `03_three_models_final_depths.png`: 세 방법 최종100만의1~15회 성능.
4. `04_final_easy_depths.png`: 최종1~4회 성능.
5. `05_late_easy_performance_changes.png`: 후반 쉬운 깊이 능력 변화, 각 시드 표시.
6. `06_seed_trajectories_and_confidence_intervals.png`: 시드별 궤적과95% t 구간.

실제 Direct-4 측정값이 없으면 위 결과물을 만들지 않습니다. 테스트에서 사용하는 임의 수치는
`TEST FIXTURE, NOT RESEARCH RESULTS`로 표시하고 임시 폴더에서만 생성 후 제거합니다.

## 검증과 해석 제한

```powershell
python -B -m unittest discover -s direct4_control_tests -v
```

실행하는 짧은 재개 smoke test는 임시 모델의1,005+7+7=1,019 transition뿐입니다.
실제 설정의 warm-up과 optimizer state를 통과한 뒤 복구하여 다음 궤적/optimizer/replay/
target/RNG가 완전 일치하는지 확인합니다. 임시 체크포인트는 제거되며 연구 결과에 포함하지 않습니다.
100,000 간격 저장은 설정과 기존 저장 분기를 확인한 것이며, 검증에서10만까지 학습하지 않습니다.

시드가3개뿐이므로 신뢰구간은 넓고 불확실합니다. 생성 길이와 최단 해결 거리는 다릅니다.
Direct-4의 학습범위 밖은5~15, 다른 두 방법의 최종 학습범위 밖은11~15입니다.
고정1~4/각 깊이 비교를 우선하고, 서로 다른 범위의 평균을 같은 범위처럼 해석하지 않습니다.
Direct-4와 Curriculum-10 비교는 학습 범위도 달라서 커리큘럼 순서의 효과만 분리해 증명하지 못합니다.
아직 Direct-4의 성공률이나 붕괴 여부는 알 수 없습니다. 실제 학습과 평가 후 판단합니다.
