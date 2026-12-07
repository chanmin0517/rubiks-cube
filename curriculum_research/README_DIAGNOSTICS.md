# 저장된 DQN 실험의 읽기 전용 진단

기존 `curriculum_research` 폴더에 `diagnostics/`, `tests/test_diagnostics.py`, 이 문서를 **새로 추가**합니다. `lab/`와 `config.yaml`은 수정하지 않습니다. 학습 시 코드 해시는 `lab/*.py`를 대상으로 하므로, 진단 코드를 별도 패키지에 두어 기존 checkpoint의 해시와 재개 호환성을 보존합니다.

실제 장시간 학습은 실행하지 않았습니다. 저장 로그·Replay·모델·개발 평가를 읽고 짧은 Q값 추론을 수행했습니다. 실패 사례 비율은 기존 평가 행동 기록에서 계산했습니다. 아래 추가 실험 설정은 파일만 만들었으며, 새 학습은 사용자가 직접 실행해야 합니다.

## 1. 지금 확인된 사실

**Direct는 처음부터 전혀 학습하지 못한 것이 아닙니다. 학습 후반에 기존 능력이 무너졌습니다.**

| Direct seed | 전체 성공 에피소드 | 최종 Replay 성공 전이 / 100,000 | 최종 1회 섞기 역회전 선택 |
|---|---:|---:|---:|
| 22 | 11,077 | 425 (0.425%) | 0/12 |
| 42 | 10,645 | 8 (0.008%) | 0/12 |
| 123 | 10,388 | 181 (0.181%) | 0/12 |

같은 학습에서 Curriculum은 각각 135,185 / 133,048 / 132,405개의 성공 에피소드가 있었고, 최종 Replay의 성공 전이는 2,572 / 2,271 / 2,533개입니다. 1회 상태의 정답 역회전은 세 모델 모두 12/12에서 선택했습니다.

성공 보상 발생 횟수는 **성공 에피소드마다 terminal +1이 한 번 발생한다는 구현과, 저장된 에피소드 보상 합 공식의 일치**를 확인한 뒤 추론했습니다. 과거 모든 행동의 원시 reward가 개별 로그에 저장되어 있었던 것은 아닙니다. 최종 Replay에서는 reward=+1 수와 terminal 수를 직접 셌으며 일치했습니다.

Direct의 저장 개발 평가에서 1회 섞기 성공률은 다음과 같습니다. 같은 고정 12개 상태이며 100행동 제한입니다.

| 학습 스텝 | seed22 | seed42 | seed123 |
|---|---:|---:|---:|
| 400,000 | 100% | 100% | 91.67% |
| 600,000 | 91.67% | 83.33% | 91.67% |
| 800,000 | 0% | 0% | 0% |
| 1,000,000 | 0% | 0% | 0% |

이는 학습 초반의 성공 경험 부재만으로 최종 0%를 설명할 수 없다는 증거입니다. 무작정 학습량만 더 늘리면 해결된다는 결론도 현재 증거로는 뒷받침되지 않습니다.

## 2. 구현 검증과 미확인 범위

저장 모델 6개에서 확인한 항목:

- 실제 학습 코드/환경 해시와 checkpoint 해시 정보 일치.
- 100만 스텝에서 optimizer 업데이트 수 **249,751회**, 모든 optimizer parameter의 step counter도 일치.
- checkpoint 시점은 target 갱신 배수이며 Online/Target 가중치가 일치.
- 최종 ε가 0.05이며 저장된 전역 ε 스케줄과 일치.
- terminal reward, terminal 다음 완성 상태, nonterminal reward의 Replay 불일치 **0건**.
- 에피소드 보상 합 불일치 **0건**, 로그가 checkpoint까지의 환경 스텝과 에피소드 수를 설명.
- 54색/중심 상태 범위, 12개 행동 번호, 학습과 평가의 원핫 인코딩 일치.
- 환경 회전과 평가용 전이 72개 비교 일치. terminal Bellman target은 +1, 시간 제한 nonterminal은 bootstrap 유지.

검사한 범위에서 **최종 0%를 설명하는 구현 오류는 확인되지 않았습니다.** 이를 코드 전체의 무결성 증명이라고 해석하지 않습니다. 저장 스냅샷만으로 과거 매 1,000스텝의 Target 복사를 모두 입증할 수는 없습니다. 그 부분은 현재 코드 검사와 짧은 주기 테스트로 검증합니다.

Curriculum seed22는 재개 전후 로그 1,260개 행이 같은 global_step으로 중복됩니다. 내용 충돌은 0이며 분석에서 새 세션을 우선해 중복을 제거했습니다. 이는 append 방식으로 원본 로그를 보존한 결과이며, 중복 합산하지 않았습니다.

## 3. Q값과 반복 정책

Direct seed42에서 `U`를 한 번 돌린 상태의 예:

- 정답 `U'`: Q ≈ **1.34535**
- 실제 선택 `D'`: Q ≈ **1.48262**
- 정답을 즉시 실행하는 실제 반환값: **1.0**

현재 reward/gamma 조건에서 가능한 반환값은 1을 넘을 수 없습니다. 즉시 완성하지 못하는 행동의 반환값은 느슨하게 잡아도 `-0.01 + 0.99*1 = 0.98` 이하입니다. 따라서 상당한 Q 과대추정과 잘못된 행동 순위가 실제로 관찰됐습니다. 모든 작은 1 초과 오차가 정책 붕괴를 뜻하지는 않으며, 정답보다 잘못된 행동을 높게 매기는 현상이 핵심입니다.

최종 Direct의 실패 사례에서, 주 평가 1~15회 상태를 합쳐 계산한 비율:

| seed | 동일 행동 연속 비율 | 즉시 역회전 비율 | 상태 재방문 비율 |
|---|---:|---:|---:|
| 22 | 8.46% | 85.48% | 93.25% |
| 42 | 10.91% | 83.04% | 92.98% |
| 123 | 9.36% | 84.40% | 92.87% |

동일/역회전 비율의 분모는 실패 에피소드의 인접 행동 쌍 수, 재방문의 분모는 실패 에피소드의 행동 수입니다. BFS 사례는 제외합니다. `F'→F→F'→F` 같은 반복이 실제 행동 기록에 있습니다.

**확인된 현상:** 후반 성능 붕괴, Q 과대추정/오순위, Greedy 반복, 최근 Replay 성공 전이 감소.

**원인 가설:** 넓은 깊이 범위의 희소 성공 신호, 15만 스텝 이후 낮은 탐험, FIFO에서 성공 경험의 비중 감소, max-bootstrap과 함수 근사 간 불안정한 상호작용. 이 중 하나가 단독 원인이라고 확인하지 않았습니다. 성공 경험 감소와 정책 붕괴는 서로 영향을 줄 수 있어 원인/결과를 단정하지 않습니다.

## 4. 진단 명령: 새 학습 없음

기존 `curriculum_research` 폴더에서, 기존 실험에 사용한 Python 환경으로 실행합니다.

```powershell
# 로그·최종 Replay·모델·실패 행동·인코딩 검사
python -m diagnostics.audit

# 저장된 Direct 중간 checkpoint까지 읽기: checkpoint마다 1회 상태 12개 Q값만 추론
python -m diagnostics.audit --trajectory

# 특정 모델의 12개 정답 역회전 Q값, Greedy, 순위 출력
python -m diagnostics.qvalues --checkpoint experiments/direct/seed_42/checkpoints/latest.pt

# 저장된 개발 평가로 단계/망각 분석: 새 정책 평가 없이 JSON 재분석
python -m diagnostics.stages

# 단계별 전체 test 평가 명령 15개를 출력만 함
python -m diagnostics.stages --print-commands

# 진단용 비교 실험 설정만 생성
python -m diagnostics.plan

# 추가한 짧은 진단 단위 테스트
python -m unittest discover -s tests -p test_diagnostics.py -v
```

기본 결과 위치는 `diagnostic_runs/diagnosis_001`, `qvalues_001`, `stages_001`, `plans_001`처럼 새 폴더입니다. 같은 출력 폴더를 지정하면 덮어쓰지 않고 오류로 종료합니다. 기존 모델/로그/평가 파일에 쓰지 않습니다.

`audit.json`, `success_experiences.csv`, `one_move_qvalues.csv`, `failed_episode_ratios.csv`, `direct_q_trajectory.csv`에 수치를 기록합니다. 단계 분석은 `curriculum_stages.csv`, `retention_per_seed.csv`, `development_all_depths.csv`와 실제 관측 그래프를 생성합니다.

## 5. Curriculum의 능력 유지/망각

이미 저장된 **동일 개발 평가셋**에서 4회 문제의 시드 평균:

| checkpoint | 학습 범위 | 4회 성공률 |
|---|---|---:|
| 200k | 1~2 | 81.77% |
| 400k | 1~4 | 85.42% |
| 600k | 1~6 | 79.17% |
| 800k | 1~8 | 78.65% |
| 1M | 1~10 | 71.35% |

1회 상태는 첫 단계 종료부터 마지막까지 세 seed 모두 100%를 유지했습니다. 반면 2회 상태는 첫 학습 단계 종료 대비 평균 약 8.33%p 하락했고, 4회 상태는 해당 단계 종료 대비 평균 **14.06%p 하락**했습니다. 4회 하락 폭은 seed22 −6.25%p, seed42 −21.875%p, seed123 −14.0625%p입니다.

기존 쉬운 상태의 능력 손실/망각 양상은 관찰됩니다. 다만 이 분석만으로 커리큘럼 전환 자체가 유일한 원인이라고 단정할 수 없습니다. Direct도 고정 범위에서 능력이 무너졌습니다. 개발 깊이 4의 고유 상태는 64개뿐이므로 실제 전체 상태의 성능이나 메커니즘을 확정하지 않습니다.

단계별 전체 최종 test 재평가는 기존 기능으로 지원됩니다.

```powershell
python -m lab.evaluate --checkpoint experiments/curriculum/seed_22/checkpoints/step_400000.pt --allow-partial --output diagnostic_runs/curr22_step400k_full_test
```

이 명령은 **새 학습은 없지만 14,320개 전체 문제를 평가하므로 짧은 진단보다 오래 걸립니다. 이번 작업에서는 실행하지 않았습니다.** `diagnostics.stages --print-commands`가 3개 seed × 5개 단계의 명령을 출력합니다. 새 출력 경로를 사용하므로 기존 평가를 보호합니다.

## 6. 이전 Direct-4와 현재 조건

| 항목 | 이전 Direct-4 | 현재 실험 |
|---|---|---|
| 학습 깊이 | 고정 1~4 | Direct 고정 1~10, Curriculum 2→4→6→8→10 |
| 예산 | 200,000 | 1,000,000 |
| Batch | 64 | 128 |
| Replay | 50,000 | 100,000 |
| 평가 제한 | 30 | 100 |
| 실제 비교 seed | 11 하나 | 22,42,123 |
| 평가 상태 | walk 중복 허용 | 깊이별 고유 상태 |
| ε 감소 구간 | 150k: 전체 예산의 75% | 150k: 전체 예산의 15% |

큐브 전이 소스는 동일했습니다. 네트워크 256×2, reward, gamma, learning rate, warm-up, 업데이트 빈도, 학습 에피소드 제한 30 등은 같습니다. 평가 seed 숫자가 같아도 생성 알고리즘/중복 처리 방식이 달라 같은 평가셋이 아닙니다. 이전 87.4%와 현재 수치를 통제 비교로 해석하지 않습니다.

## 7. 최소 추가 실험과 실행 명령

### A. 학습 없이 먼저 할 일

`audit --trajectory`와 `stages`는 수행 완료했습니다. Direct의 중간 400k 모델은 이미 훨씬 나았으므로 최종 1M 모델만 보고 ‘처음부터 학습 실패’라고 결론 내리면 안 됩니다. 전체 test에서 확인하려면 사용자가 별도 평가할 수 있습니다.

```powershell
python -m lab.evaluate --checkpoint experiments/direct/seed_22/checkpoints/step_400000.pt --allow-partial --output diagnostic_runs/direct22_step400k_full_test
```

이 평가는 학습이 필요 없지만 전체 평가라 추가 시간이 듭니다. 새로운 데이터 생성/모델 학습 없이 기존 파일로 수행 가능합니다.

### B. 우선순위 1: 현재 조건의 Direct-4 통제 실험

`diagnostics/configs/direct4_current.yaml`은 현재 하이퍼파라미터·100만 예산·seed 22/42/123·동일 평가셋 생성 조건을 유지하고, Direct 깊이만 1~4로 바꿉니다. 공통 validator를 만족시키기 위한 단일-stage 설정이 있지만 이 설정은 **Direct 전용**입니다. Curriculum이나 전체 train sweep을 이 설정으로 실행하지 마세요.

```powershell
python -m lab.prepare --config diagnostics/configs/direct4_current.yaml

# 우선 seed22 하나로 pilot. 필요하면 나머지 두 seed까지 반복
python -m lab.train --config diagnostics/configs/direct4_current.yaml --method direct --seed 22
python -m lab.train --config diagnostics/configs/direct4_current.yaml --method direct --seed 42
python -m lab.train --config diagnostics/configs/direct4_current.yaml --method direct --seed 123

python -m lab.evaluate --config diagnostics/configs/direct4_current.yaml --checkpoint experiments_direct4_matched/direct/seed_22/checkpoints/latest.pt
```

42/123의 평가도 경로 seed를 바꿉니다. 체크포인트 200k/400k/…가 함께 저장되므로 이전 예산 시점과 후반 붕괴를 한 실행에서 관찰할 수 있습니다. 같은 최종 평가 문제에서 **각 평가 깊이별**로 기존 Direct-10과 비교하세요. 서로 다른 학습 범위를 사용한 macro in/out 평균을 그대로 비교하지 않습니다. pilot 한 seed 결과를 일반적 결론으로 보고하지 않습니다.

### C. 조건부 우선순위 2: 탐험 감소만 늦춘 Direct-10

원인 가설을 분리하기 위한 선택적 실험입니다. 기존 Direct-10과 총 예산/다른 설정은 같고 ε 감소 구간만 150k→1M으로 변경합니다. 이 실험이 성능을 개선할 것이라고 보장하지 않습니다.

```powershell
python -m lab.prepare --config diagnostics/configs/direct10_slow_epsilon.yaml
python -m lab.train --config diagnostics/configs/direct10_slow_epsilon.yaml --method direct --seed 22
python -m lab.evaluate --config diagnostics/configs/direct10_slow_epsilon.yaml --checkpoint experiments_direct10_slow_epsilon/direct/seed_22/checkpoints/latest.pt
```

pilot에서 확인할 필요가 있으면 42/123도 같은 설정으로 반복합니다. 새 출력 폴더를 사용하므로 기존 실험을 덮어쓰지 않습니다. 위 명령들은 준비만 했고 실행하지 않았습니다. 현재 기본 DQN·기존 모델·base config는 변경하지 않았습니다.

## 8. 해석 제한

후반 Q 오순위·반복 정책과 성공 경험 감소는 확인됐지만, 이 현상을 만든 유일 원인은 저장 파일만으로 식별할 수 없습니다. terminal transition의 비율이 낮다는 사실도 성공 경험의 유용성·상태 커버리지·정답 행동별 빈도를 모두 설명하지 않습니다. 기존 100만 스텝 결과는 그대로 보존하고, 사후 선정한 좋은 checkpoint를 원래 최종 모델 대신 몰래 대체하지 마세요. 중간 모델 분석은 별도 사후 진단으로 구분해야 합니다.
