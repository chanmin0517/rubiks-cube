# 커리큘럼 학습과 DQN 큐브 일반화 실험

**연구 주제:** DQN 기반 3×3×3 루빅스 큐브 해결에서 커리큘럼 학습이 일반화 성능에 미치는 영향.

Direct는 처음부터 1~10회 섞기를, Curriculum은 1~2 → 1~4 → 1~6 → 1~8 → 1~10회를 학습합니다. 두 방식 모두 **학습 환경 행동 1,000,000회**입니다. 평가·섞기·리셋 행동은 학습 예산에 합산하지 않습니다.

기존 `rubiks_research`의 큐브 전이, 기본 DQN 네트워크, Replay, Bellman 계산을 재사용하고 새 실험 실행기를 추가했습니다. 이전 파일/모델/로그는 수정하거나 삭제하지 않습니다. 이전 최대 깊이 비교 실험과 본 실험은 연구 질문·예산·평가 분포가 다르므로 결과를 합치지 않습니다. 과거 모델을 불러오는 사전학습 기능은 없습니다.

**제작 중 실제 100만 스텝 실험을 실행하지 않았습니다.** 단위 테스트와 임시 폴더의 소형 20스텝 스모크 테스트만 수행했습니다. 이 테스트 모델·점수·그림은 임시 검증용이며 배포하는 연구 결과가 아닙니다. 새 연구의 성공률이나 우열을 미리 주장하지 않습니다.

## 1. 프로젝트 구조와 파일

기존 프로젝트 아래 새 `curriculum_research` 폴더에 배치합니다.

```text
curriculum_research/
  config.yaml                   # 모든 공통 실험 조건
  requirements.txt
  cube_env.py                   # 기존 검증 환경 복사본
  gym_adapter.py                # 선택 사항인 기존 Gym 호환 검사
  lab/
    common.py                   # YAML 검증, 해시, 경로
    environment.py              # 기존 환경/섞기 규칙 재사용
    dqn.py                      # 기존 기본 DQN/Replay + 평균 Q 로그
    schedule.py                 # Direct/단계 고정 스케줄
    engine.py                   # 환경 한 스텝, 전역 카운터, 전체 체크포인트
    train.py                    # 사용자가 실행하는 학습/개발 평가
    prepare.py                  # 중복 없는 공통 평가셋
    evaluate.py                 # 학습과 분리된 Greedy 평가
    report.py                   # 실제 측정 결과의 CSV/통계/그림
    sweep.py                    # 2방식 × 3시드 명령 목록/순차 실행
    viewer_agent.py             # 기존 3D 뷰어와 연결
  tests/
  experiments/
    evaluation/fixed_eval_states/
      test.json                 # 최종 평가셋
      development.json          # 학습 중 점검 전용, 별도 고정 시드
    direct/seed_22/              # 사용자가 학습하면 생성
    direct/seed_42/
    direct/seed_123/
    curriculum/seed_22/
    curriculum/seed_42/
    curriculum/seed_123/
    reports/report_001/         # 실제 최종 평가 후 생성
```

`lab`의 상대 경로는 현재 터미널 위치가 아니라 이 연구 폴더 기준으로 해석합니다. 기존 상위 폴더의 `train.py`와 혼동하지 마세요. 여기서는 `python -m lab.train`을 사용합니다.

## 2. 설치와 짧은 테스트

Windows PowerShell 기준입니다. 경로는 실제 설치 위치에 맞춥니다.

```powershell
cd "C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

이하 `python`은 위 가상환경을 선택한 경우를 뜻합니다. VS Code에서 `.venv`의 Python을 선택하거나, 각 명령의 `python`을 `.\.venv\Scripts\python.exe`로 바꾸세요. PowerShell 활성화 스크립트 실행은 필수가 아닙니다.

## 3. State·Action·Reward 검증

- State: 면 순서 U,D,L,R,F,B, 각 면 행 우선 9개, 전체 54개 색 0~5. 신경망 입력은 54×6 = 324차원 원핫입니다.
- Action: `U,U',D,D',L,L',R,R',F,F',B,B'`의 12종 90도 회전. 각 면을 밖에서 본 시계 방향이 기본 회전입니다.
- Reward: 완성 행동 +1, 그 외 행동 -0.01. 성공 행동에 감점을 추가하지 않습니다. 일부 맞춘 스티커 수는 보상/관측으로 사용하지 않습니다.
- 성공은 terminal, 시간 제한은 truncation입니다. 마지막 제한 행동에서 완성하면 성공을 우선합니다.
- 섞기에서는 직전 역회전과 같은 행동 3연속을 금지합니다. 동일 방향 2연속은 허용합니다. 해결 시에는 12개 행동을 모두 허용합니다.
- 섞기 길이·경로·정답·현재 커리큘럼 단계는 DQN 관측에 포함하지 않습니다. 경로는 재현/검증용으로만 보관합니다.
- 완성 상태로 우연히 섞인 경우 같은 깊이에서 다시 생성합니다. 학습/평가 모두 미완성 상태에서 시작합니다.

역회전, 네 번 회전, 섞기 역순 복원, 색/중심 보존에 더해 독립적으로 작성한 6면 인접 띠 기준과 코너 방향 합 mod 3, 에지 뒤집힘 합 mod 2, 코너/에지 순열 패리티를 검사합니다. 이는 테스트에 의한 검증이며 모든 프로그램 동작의 형식적 증명은 아닙니다.

## 4. 기본 DQN과 공통 하이퍼파라미터

| 항목 | 설정 |
|---|---|
| 총 학습 예산 | 방식·시드별 1,000,000 환경 행동 |
| 최종 학습 시드 | 22,42,123: 2방식 × 3시드 = **6회 실험** |
| 네트워크 | 324 → 256 ReLU → 256 ReLU → 12 |
| 학습률 / Optimizer | 0.0001 / Adam |
| Gamma | 0.99 |
| Batch / Replay | 128 / FIFO 100,000 전이 |
| Replay 샘플링 | 균등·무복원 미니배치 |
| Replay Warm-up | 1,000 환경 스텝 |
| 학습 빈도 | 4 환경 스텝마다 |
| Target 업데이트 | 1,000 환경 스텝마다 hard copy |
| TD Loss / Gradient | Huber(SmoothL1) / norm clip 10 |
| ε 시작·최소 | 1.0 / 0.05 |
| ε 감소 | **전역** 첫 150,000 스텝 동안 선형 감소, 이후 0.05 |
| 학습 에피소드 제한 | 30 행동: 기존 미지정 항목의 설정 유지 |
| 평가 에피소드 제한 | 100 행동: 요청한 값 적용 |
| 보상 | 성공 +1, 미완성 -0.01 |
| 개발 평가 / 저장 | 전역 100,000 스텝마다 및 단계 경계 |
| 진행 로그 | 1,000 스텝마다 |
| 장치 / 스레드 | 기본 CPU / 2 |
| 최종/개발 평가 시드 | 900001 / 800001, 학습 시드와 별개 |

네트워크·ε·warm-up·학습 빈도·Huber·clip·학습 행동 제한은 기존 구현에서 가져왔습니다. ε를 100만 스텝 내내 선형 감소시키는 설정이 아니라, **100만 스텝의 공통 global_step을 입력으로 사용하여 처음 15만 스텝에만 감소**하는 기존 스케줄입니다. Curriculum 단계 전환에서 ε를 다시 높이지 않습니다. 이 값들은 검증된 최적값이 아닙니다. 다른 설정을 시험하려면 사용자 판단으로 새 YAML과 새 `experiments_root`를 만들어 모든 조건에 동일하게 적용하세요.

사용한 알고리즘은 기본 DQN입니다. Double DQN, Dueling, Prioritized Replay, Beam/A* 탐색, 행동 마스킹을 넣지 않았습니다.

Bellman 목표는 `reward + gamma * (1-terminated) * max Q_target(next_state)`입니다. 시간 제한·단계 경계의 외부 종료에서는 bootstrap을 유지합니다. 단계 경계로 에피소드가 잘리는 경우 별도 `stage_boundary`로 기록하며 성공/자연 시간 제한과 구분합니다.

두 방식은 같은 학습 시드 번호에서 **새로 랜덤 초기화한 동일 초기 가중치**로 출발하도록 paired-seed 설계를 사용합니다. 한 방식에서 학습한 가중치를 다른 방식에 전달하지 않습니다. 실제 초기화 seed와 초기 가중치 해시를 manifest에 저장합니다.

## 5. Direct와 Curriculum

### Direct

1~10 정수 깊이를 매 에피소드 균등 샘플링하고 처음부터 끝까지 바꾸지 않습니다. 이전 모델 없이 시작합니다.

### Curriculum

| 단계 | 깊이 범위 | 단계 스텝 | 누적 완료 스텝 |
|---|---|---:|---:|
| 1 | 1~2 | 200,000 | 200,000 |
| 2 | 1~4 | 200,000 | 400,000 |
| 3 | 1~6 | 200,000 | 600,000 |
| 4 | 1~8 | 200,000 | 800,000 |
| 5 | 1~10 | 200,000 | 1,000,000 |

성공률에 따라 자동 승급하지 않습니다. 정해진 전역 스텝 경계에서만 범위가 바뀝니다. `200000`번까지의 행동은 1단계이며 다음 행동부터 2단계입니다. 하나의 학습 명령이 이 다섯 단계를 연속 수행합니다.

네트워크·Target·Optimizer 모멘텀·Replay·RNG·ε·global_step을 유지합니다. Target은 단계마다 새 Online 모델로 교체하지 않고 기존 전역 1,000스텝 갱신 일정만 따릅니다. Replay에는 이전 단계의 전이가 남아 있다가 FIFO로 교체되므로, 범위 변경 직후 미니배치의 경험 깊이 분포는 새 에피소드 깊이 분포와 다를 수 있습니다.

경계가 에피소드 중간이면 현재 전이를 저장한 뒤 에피소드를 외부 절단하고, 새 범위에서 새 에피소드를 시작합니다. 추가 학습 행동은 세지 않습니다. 단계가 바뀐 직후 가중치는 재초기화되지 않습니다. 쉬운 깊이도 새 범위의 균등 추출에 계속 포함됩니다. 에피소드 시작 깊이는 균등하지만 어려운 에피소드가 더 길면 전이 수 기준 깊이 비중은 균등하지 않을 수 있습니다.

## 6. 평가셋 준비

```powershell
python -m lab.prepare --config config.yaml
```

기본 고정 평가셋을 생성해 포함했습니다. 재실행 시 동일함을 검증하고 유지합니다. 기존 파일과 생성 규칙/시드가 다르면 덮어쓰지 않고 중단합니다.

**최종 평가:** 1~15회 섞기, 깊이별 목표 1,000개 **고유 상태**. 각 깊이 안에서 중복을 제거합니다. 깊이 간, 최종/개발 평가 간, BFS 평가와 주 평가 간에는 상태 중복이 있을 수 있습니다.

낮은 1~3회는 모든 합법적 정확 길이 회전열을 열거한 뒤 상태를 중복 제거합니다. 1회는 12개, 2회는 114개밖에 없으므로 전부 사용하고 실제 n을 기록합니다. 3회는 가능한 1,080개 중 고정 시드로 1,000개를 선택합니다. 더 깊은 경우 제한 랜덤 워크에서 고유 상태가 목표 개수만큼 모일 때까지 추출합니다. 한도까지 못 채우면 전체 고유 상태 수가 불명확하므로 임의의 작은 표본을 전수로 부르지 않고 오류로 중단합니다.

**주 평가 고유 상태 수:** 1회 12개 + 2회 114개 + 3~15회 각각 1,000개 = **13,126개**.

**별도 전수 평가:** 정확한 최단 QTM 거리 BFS shell 1·2·3에 12·114·1,068개 = **1,194개**. 주 평가와 합산하지 않습니다. 기본 최종 평가 전체 레코드는 **14,320개**입니다. `exhaustive_max_depth=0`으로 별도 전수를 끌 수 있으며 더 큰 깊이는 cap과 비용을 확인하세요.

**개발 평가:** 별도 고정 시드로 깊이별 목표 64개 고유 상태, 총 908개. 학습 전 step 0, 100,000스텝마다, 단계 경계에 측정합니다. 최종 test 파일은 학습 루프에서 읽지 않습니다. 개발 평가로 조기 종료하거나 최고 모델을 골라 예산을 바꾸지 않습니다.

JSON에는 상태·검증용 경로·id·실제 n·전체 커버 여부·환경/규칙 해시를 저장합니다. 모든 모델에 같은 저장 상태를 제공합니다. 최종 평가 파일 SHA-256이 다르면 비교를 거부합니다.

**섞기 길이는 최단 거리가 아닙니다.** 또한 평가 seed를 분리해도 낮은 깊이에서는 상태 자체가 학습과 겹칠 수 있습니다. ‘학습 범위 밖’은 주 평가에서는 **회전열 길이 범위 밖**을 뜻하며, 완전히 처음 보는 상태 집합이나 최단 거리 밖임을 보장하지 않습니다. 정확한 최단 거리 평가는 별도 BFS 결과에만 사용합니다.

## 7. 사용자가 직접 실행할 학습 명령

이 명령을 실행할 때만 실제 학습이 시작합니다. 기존 구버전 모델을 사용하지 않습니다.

```powershell
# Direct
python -m lab.train --method direct --seed 22
python -m lab.train --method direct --seed 42
python -m lab.train --method direct --seed 123

# Curriculum: 한 명령이 5단계를 연속 학습
python -m lab.train --method curriculum --seed 22
python -m lab.train --method curriculum --seed 42
python -m lab.train --method curriculum --seed 123
```

전체 6회 명령 목록만 확인하려면:

```powershell
python -m lab.sweep --phase train
```

전체 6회를 실제 순차 실행하려면:

```powershell
python -m lab.sweep --phase train --execute
```

한 방식·시드의 실험 폴더가 이미 있으면 새 학습은 중단합니다. 완료된 실행이 섞여 있으면 sweep을 그대로 재실행하지 말고 남은 조건을 개별 실행하세요. 같은 조건의 중단 학습은 아래처럼 재개합니다.

```powershell
python -m lab.train --method curriculum --seed 22 --resume experiments/curriculum/seed_22/checkpoints/latest.pt
```

Direct도 `--method direct`와 해당 경로를 사용합니다. Resume는 남은 **공통 100만 스텝 예산 안에서만** 이어갑니다. 추가 100만 스텝을 부여하지 않습니다. 설정·코드·환경이 저장 당시와 달라지면 오류가 납니다. 더 최신 보관 체크포인트가 있는데 이전 것으로 되돌아가 덮어쓰는 동작도 거부합니다.

## 8. 체크포인트와 로그 관리

```text
experiments/curriculum/seed_22/
  config.yaml                   # 실제 설정 스냅샷
  manifest.json                 # 초기화·소스·환경 해시, 버전, 유지 정책
  status.json                   # 완료 여부, 전역/단계 진행
  checkpoints/
    latest.pt                   # 전체 학습 상태: 정상 저장 때만 갱신
    step_100000.pt              # 전역 주기별 보관본, 덮어쓰기 금지
    step_200000.pt              # 단계 경계 포함
    ...
  logs/session_000/
    episodes.csv                # 보상·길이·깊이·단계·종료 원인
    progress.csv                # TD loss·평균 Q(s,a)·ε·전역/단계 스텝
  logs/session_001/             # 재개 시 새 세션, 기존 로그 보존
  tensorboard/session_000/
  development/step_100000.json  # 개발 평가 깊이별 성공률
  evaluation/test_step_.../
    cases.jsonl
    summary.json
    depth_metrics.csv
```

전체 checkpoint에 Online·Target·Optimizer·Replay와 Replay RNG, 전체/단계 스텝, 현재/다음 단계, ε 스케줄, 환경 현재 에피소드의 seed/행동, Torch/탐험/섞기/깊이 난수 상태와 설정을 저장합니다. 진행 중 에피소드도 복원합니다.

Ctrl+C를 누르면 현재 전이 또는 평가를 마무리한 뒤 저장합니다. 강제 종료 시 마지막 성공한 체크포인트까지 재개됩니다. 새 run은 기존 폴더를 덮어쓰지 않고, 재개는 기존 CSV를 잘라내지 않고 새 로그 세션을 만듭니다. `latest.pt`와 `status.json`만 해당 run의 최신 상태로 정상 갱신하며, 시점별 checkpoint와 평가 기록은 보호합니다.

최신 체크포인트 하나가 Replay를 포함해 수십 MB가 될 수 있으므로 6회 실험의 보관본·TensorBoard·상세 평가에 필요한 디스크 공간을 확인하세요.

TensorBoard:

```powershell
python -m tensorboard.main --logdir experiments
```

## 9. 특정 체크포인트와 전체 최종 평가

```powershell
python -m lab.evaluate --checkpoint experiments/direct/seed_22/checkpoints/latest.pt
python -m lab.evaluate --checkpoint experiments/curriculum/seed_22/checkpoints/latest.pt
```

모든 6개 최종 모델 평가:

```powershell
python -m lab.sweep --phase evaluate --execute
```

학습 중간 모델을 별도로 보고 싶으면 명시적으로 허용합니다. 최종 test 반복 확인은 결과에 맞춘 튜닝을 유도할 수 있으므로 단계별 점검에는 기본 개발 평가를 먼저 사용하세요.

```powershell
python -m lab.evaluate --checkpoint experiments/curriculum/seed_22/checkpoints/step_200000.pt --allow-partial
```

평가는 CPU Greedy `argmax Q`입니다. 동률은 인덱스가 작은 행동을 택합니다. ε·탐험·학습·Replay 업데이트·행동 제한·탐색 알고리즘을 사용하지 않으며, 평가 전후 모델의 train/eval 모드를 복원합니다. 반복 상태를 발견해도 100회 제한까지 계속하여 실제 재방문 횟수를 기록합니다.

성공률, 성공한 경우 평균 회전 수(null이면 성공 없음), 실패 포함 평균 행동 수, 상태 재방문 횟수, 즉시 역회전 횟수, 동일 행동 반복 횟수, 제한 도달 실패율, 재방문 동반 제한 실패율을 저장합니다. `revisit_timeout`은 실패가 반복 상태를 포함했다는 관찰 분류이며 그 반복이 유일한 실패 원인이라는 인과 주장은 아닙니다.

체크포인트별 실제 학습 범위 내/외 성공률은 **깊이별 성공률의 동일 가중 macro 평균**입니다. 최종 모델끼리의 공통 구분은 1~10 vs 11~15입니다. 중간 단계의 동적인 범위 내/외 평균은 비교하는 평가 깊이가 달라질 수 있으므로 동일 깊이별 곡선도 함께 보세요.

## 10. 보고서용 분석과 그래프

실제 학습·평가가 끝난 뒤:

```powershell
python -m lab.report
```

미완료 조건이 있으면 기본적으로 중단합니다. 진행 중 임시 정리는 `--allow-missing`을 명시하세요. 이때 실제 n과 누락 조건을 기록하며 n=1에서는 CI가 없습니다. 실제 최종 평가가 전혀 없으면 가짜 결과를 만들지 않고 오류를 표시합니다.

각 실행은 `experiments/reports/report_001`, 다음은 `report_002`처럼 새 폴더를 생성해 기존 보고서를 보존합니다.

| 파일 | 내용 |
|---|---|
| `final_depth_comparison.csv` | 방식 × 평가 깊이 × 지표의 seed 평균·표본 표준편차·95% CI |
| `per_seed.csv` | seed별 실제 최종 측정값 |
| `development_learning_curves.csv` | 전역 스텝별·깊이별 개발 성공률 |
| `reward_learning_curves.csv` | 에피소드 종료 시점의 1,000스텝 구간별 보상 평균 |
| `range_comparison.csv` | 최종 공통 범위 내/외 성공률 |
| `paired_success_differences.csv` | 동일 시드에서 Curriculum−Direct 성공률 차이 |
| `stage_changes.csv` | 이전 쉬운 깊이의 경계 전·후 개발 평가 변화 |
| `stage_change_summary.csv` | 다음 단계 종료까지의 쉬운 상태 변화 요약 |

PNG와 PDF 그래프:

1. 학습 스텝별 평균 에피소드 보상: `reward_learning_curves`.
2. 모든 평가 깊이별 개발 성공률 곡선: `development_success_learning_curves`.
3. Direct/Curriculum 최종 성공률: `final_unique_walk_success_rate`.
4. 최종 범위 내/외 비교: `in_vs_out_range`.
5. 쉬운 상태의 단계 전환 후 변화: `stage_transition_changes`.
6. 개별 seed 분포: `seed_distribution`.
7. 성공 시 평균 회전 수: `final_unique_walk_mean_solution_moves`.
8. 상태 재방문·즉시 역회전·실패율 그래프: `final_unique_walk_mean_state_revisits`, `...mean_immediate_inverses`, `...timeout_rate`.

BFS 전수 결과는 `final_exhaustive_...`로 별도 표시합니다. 성공 회전 수는 최단 거리를 별도로 계산하지 않은 주 평가에서 최적성 지표가 아닙니다.

보상 곡선은 자연 성공/시간 제한으로 끝난 에피소드만 포함하고 단계 경계/예산 종료로 잘린 에피소드는 제외합니다. 재개 로그가 겹친 경우 같은 종료 global_step에서 새 세션 기록을 우선하되 원본 파일을 수정하지 않습니다.

H3는 경계 직전 checkpoint의 개발 성능과 범위 확장 후 첫 개발 평가, 다음 단계 종료 시 성능을 비교합니다. 순간적으로 범위만 바꾼 직후에는 가중치가 그대로이므로 동일 상태의 정책도 같습니다. 그래프의 변화는 **후속 학습 도중의 관찰 변화**이며 범위 확장만의 독립적인 인과 효과를 증명하지 않습니다.

### 평균·신뢰구간 해석

독립 반복 단위는 학습 시드입니다. 1,000개 평가 상태를 독립 학습 1,000회로 취급하지 않습니다. 표본 표준편차(ddof=1)와 `mean ± t(0.975,n-1)*sd/sqrt(n)`을 사용합니다. 3개 시드에서는 CI의 불확실성이 큽니다. 최종 데이터셋 표본 추출 오차를 포함한 CI도 아닙니다. n=1은 CI/표본 std를 null로 기록하며, 모든 seed 결과가 같으면 seed 변동 CI가 0폭일 수 있습니다.

성공 조건부 회전 수는 성공이 있는 seed만 기여하고 기여 n을 표시합니다. t CI가 0~1 밖으로 나갈 수 있어 CSV는 보존하고 비율 그래프 축만 제한합니다. 다중 비교 유의성 검정은 추가하지 않았습니다. H1/H2를 확정적으로 지지한다는 결론은 실제 결과를 보고 제한과 함께 판단해야 합니다.

## 11. 기존 3D 프로그램 연결

학습된 **새 실험** 체크포인트가 생긴 뒤, 기존 프로젝트 폴더에서 실행합니다.

```powershell
cd "C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d"
$env:CUBE_CURRICULUM_CHECKPOINT = "curriculum_research/experiments/curriculum/seed_22/checkpoints/latest.pt"
python viewer_3d.py --policy curriculum_research.lab.viewer_agent:choose_action
```

Direct를 보려면 경로의 `curriculum`을 `direct`로 변경하고 뷰어를 재시작하세요. 모델 파일은 이전 실험과 형식이 달라 전용 adapter를 사용합니다. 기존 뷰어는 모델 시연 시작 때 새 큐브를 섞는 동작이며 정량 평가와 분리되어 있습니다. 뷰어의 행동 제한 100은 기본 최종 평가 제한과 같습니다.

## 12. 테스트 결과와 학습 전 확인

제작 환경에서 **28개 테스트 중 27개 통과, 선택 사항 Gymnasium 검사 1개 건너뛰기**입니다. 실제 장시간 학습은 실행하지 않았습니다.

검사 항목: 4회 회전/역회전/섞기, 6면 띠, cubie 방향/패리티, 324입력/12출력, 보상·종료, Bellman terminal mask, Replay 소유권·ring·복원, Direct 고정 범위, Curriculum 경계·상태 유지, 다음 업데이트 재현, 평가 순수성, 고정 데이터셋·중복 제거·낮은 깊이 전체 개수, 실제 CLI 저장/재개 시 기존 로그 보존, CSV·PNG·PDF 생성입니다.

CLI 스모크는 임시 폴더의 8-unit 은닉층과 **20스텝 예산**만 사용합니다. 이 가중치와 측정값은 실제 연구의 모델/결과로 제공하지 않습니다. 기본 실험 데이터셋만 생성하고 모델 실험 폴더는 만들지 않았습니다.

학습 전에는 다음을 확인하세요.

1. 올바른 `.venv`에서 requirements와 테스트가 실행되는지.
2. 두 방식 모두 같은 YAML·100만 스텝·기본 DQN인지.
3. config에서 초기화/ε/Replay/학습 및 평가 행동 제한을 이해했는지.
4. `lab.prepare` 검증과 고정 test/dev 파일 hash가 일치하는지.
5. 기존 출력과 충돌하지 않는 새 `experiments_root`인지.
6. CPU/GPU·라이브러리 버전·디스크 여유를 확인했는지.
7. `lab.sweep --phase train`의 6개 명령을 확인했는지.

현재 한계: 기본 DQN이 깊이 10~15 큐브를 충분히 해결할 것이라는 보장은 없습니다. 고정 예산·은닉층·탐험 스케줄은 최적화된 값이 아닙니다. 낮은 깊이 상태의 학습/평가 중복, 제한 랜덤 워크/고유 추출의 비균등 분포, seed 3회의 큰 불확실성, 단계 전환 전후 분석의 인과 해석 한계를 함께 보고하세요. 장치/버전이 바뀌면 완전한 bitwise 재현성을 보장하지 않습니다.

구현 참고: [PyTorch DQN](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html), [PyTorch checkpoint](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), [PyYAML safe_load](https://pyyaml.org/wiki/PyYAMLDocumentation).
