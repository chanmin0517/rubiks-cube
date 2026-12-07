# DQN 큐브 연구: 최대 학습 섞기 깊이와 범위 밖 일반화

연구 질문: **DQN 기반 3×3×3 루빅스 큐브 해결에서 최대 학습 섞기 깊이가 학습 범위 밖 일반화 성능에 미치는 영향**.

이 폴더는 기존 큐브 프로젝트에 추가하는 독립 실험 코드입니다. 기존 `train.py`의 자동 커리큘럼을 사용하지 않습니다. 학습된 모델은 포함하지 않으며, 작성 과정에서 장시간 학습을 실행하지 않았습니다. 그래프나 성공률 결과를 미리 만들어 넣지 않았습니다.

## 1. 준비

PowerShell에서 **이 README와 `cube_env.py`가 있는 `rubiks_research` 폴더**로 이동하세요. 기존 큐브 프로젝트의 상위 `train.py`와 혼동하지 마세요.

```powershell
cd "C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\rubiks_research"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

이하 `python` 대신 위 가상환경의 `.\.venv\Scripts\python.exe`를 사용하거나, VS Code에서 `.venv` 인터프리터를 선택하세요. PyTorch를 설치했던 Python과 실행 중인 Python이 다르면 `No module named torch`가 발생합니다.

## 2. 환경 검증과 보상

- 상태: `U,D,L,R,F,B` 면별 행 우선 54개 스티커, 색 0~5. 원핫 입력 324차원.
- 행동: `U,U',D,D',L,L',R,R',F,F',B,B'` 총 12개. 바깥에서 본 시계/반시계 방향 90도.
- 보상: 성공 행동 `+1`, 그 외 행동 `-0.01`. 성공 보상에 별도 스텝 감점을 더하지 않습니다.
- 완성 시 `terminated=True`, 제한 도달 시 `truncated=True`. 제한 마지막 행동에서 완성하면 성공을 우선합니다.
- 부분 완성 보상, 정답 경로, 스티커 일치 수, 탐색 알고리즘을 사용하지 않습니다.
- 섞기만 직전 역회전과 같은 행동의 3연속을 금지합니다. 같은 방향 2연속은 허용합니다. 해결 행동 12개는 항상 모두 허용합니다.
- 섞어서 우연히 완성 상태가 된 경우, 동일 깊이에서 다시 추출합니다. 평가도 동일하게 미완성 시작 조건을 사용합니다.

기존 `cube_env.py`를 복사해 검증했습니다. 12개 순열·역회전·4회 회전·섞기 복원·중심/색 보존 외에 손으로 작성한 6면 인접 띠 기준, 코너 방향 합 mod 3, 에지 뒤집힘 합 mod 2, 코너/에지 순열 패리티를 확인합니다. 특정 테스트 모음의 통과이지 모든 코드의 형식적 증명은 아닙니다.

## 3. 공통 실험 설정

`configs/base.json`이 모든 실험의 공통 설정입니다. 파일 키를 임의로 생략하지 말고 설정 파일을 복사해 다른 실험을 구성하세요. 비교할 모델들은 같은 파일을 사용합니다.

| 설정 | 기본값 |
|---|---|
| 최대 학습 섞기 깊이 | 2, 3, 4, 5 |
| 학습 시드 | 11, 22, 33, 44, 55: 조건별 5회, 총 20회 |
| 모델별 환경 스텝 예산 | 200,000회, 섞기/리셋 회전은 예산에서 제외 |
| 깊이 샘플링 | 매 에피소드 `1..D` 정수 균등 분포; D는 고정 |
| 에피소드 행동 제한 | 30회; 학습·평가 동일 |
| 네트워크 | 324 → 256 ReLU → 256 ReLU → 12 Q값 |
| 옵티마이저 | Adam, 학습률 0.0001 |
| 할인율 | 0.99 |
| 경험 저장소 | FIFO ring buffer, 50,000 전이, uint8 관측 |
| 배치 | 무복원 균등 샘플링 64개 |
| 학습 시작 | 환경 1,000 스텝 이후 |
| 업데이트 빈도 | 환경 4 스텝마다 1회 |
| 타깃 갱신 | 환경 1,000 스텝마다 hard copy |
| 손실/그래디언트 | Huber(SmoothL1), norm clip 10 |
| 탐험 | ε-greedy, 첫 150,000 스텝 동안 1.0→0.05 선형 감소, 이후 0.05 |
| 저장/로그 | 10,000 스텝마다 checkpoint, 1,000 스텝마다 진행 로그 |
| 기본 장치 | CPU, torch threads=2, deterministic algorithms |
| 평가 시드 | 900001; 학습 시드와 별개 네임스페이스 |
| 평가 랜덤 워크 | 깊이 1~8 각각 1,000개, 복원 추출 |
| 고유 상태 전수 평가 | 최단 QTM 거리 1~3의 BFS shell |

고정된 것은 최대 깊이 D이며 자동 증가/성공률 기반 승급이 없습니다. 에피소드 깊이는 균등하지만 어려운 에피소드가 더 오래 지속되면 **전이 수 기준 깊이 비중은 균등하지 않을 수 있습니다**. 이 비중의 차이는 샘플링 설계의 결과이며 공통 환경 스텝 예산을 유지합니다.

각 `(D, 학습 시드)`마다 새로운 네트워크·optimizer·replay를 생성합니다. 기본 시드와 D를 해시로 조합한 별도 초기화 시드를 사용하므로 같은 기본 시드 번호를 써도 다른 D의 초기 가중치는 다릅니다. manifest에 실제 초기화 시드와 초기 파라미터 해시를 저장합니다. 기존 가중치를 불러오는 옵션은 제공하지 않습니다.

리플레이 전이는 `(state, action, reward, next_state, terminated)`입니다. Bellman 목표는 `reward + gamma * (1-terminated) * max Q_target(next_state)`이며, 시간 제한 truncation에서는 bootstrap을 유지합니다. 마지막 환경 스텝에서 예산을 정확히 소진하고 종료하므로 에피소드 수 대신 동일 스텝 수로 비교합니다.

200,000은 출발점인 공통 예산이며 깊이 5의 성공을 보장하지 않습니다. 예산 변경 시 모든 조건에 똑같이 적용한 새 설정/출력 폴더로 다시 시작하세요. CPU/GPU 종류나 라이브러리 버전이 달라지면 재현성에 차이가 날 수 있습니다.

## 4. 평가셋: 먼저 한 번 생성

```powershell
python -m research.prepare --config configs/base.json
```

`data/eval_v1.json`은 이미 생성해 포함했습니다. 같은 명령을 실행하면 내용이 같은지 확인하고 유지합니다. 설정이 달라졌으면 `suite_path`를 새 파일로 지정해야 하며 기존 평가 파일은 자동 덮어쓰지 않습니다.

- 랜덤 워크 깊이 1~8마다 1,000개: 총 8,000개. 같은 상태가 여러 번 나올 수 있으며, 이것은 균등 고유 상태 표본이 아니라 제한된 랜덤 워크 분포입니다. 파일에 깊이별 고유 상태 수도 기록합니다.
- BFS 전수: 정확한 최단 거리 1에 12개, 2에 114개, 3에 1,068개: 총 1,194개. 완성 상태는 제외합니다. 랜덤 워크 평가와 합산하지 않습니다.
- `exhaustive_max_depth=0`이면 전수 평가를 끕니다. 4 이상은 상태 수와 실행 시간이 커집니다. `exhaustive_state_cap` 초과 시 불완전한 전수셋을 만들지 않고 오류로 종료합니다.
- 모든 모델에 JSON에 저장된 **같은 상태와 같은 순서**를 전달합니다. 평가기는 학습 난수로 다시 섞지 않습니다. 평가 기록에 suite SHA-256을 저장하고 다른 해시의 결과는 비교를 거부합니다.

**일반화 해석:** ‘5회 섞기’가 ‘최단 거리 5’ 또는 ‘학습에서 보지 못한 상태’임을 뜻하지 않습니다. 서로 반대 면의 회전 등 다른 상쇄가 가능하고, 낮은 깊이에서는 학습/평가 상태가 중복됩니다. 학습 시드 분리는 동일한 생성 난수의 재사용을 막지만 상태 집합 분리를 보장하지 않습니다. 랜덤 워크 깊이 밖 성능과 정확 거리 BFS 결과를 구분해 보고하세요.

## 5. 깊이별 독립 학습

각 명령은 **사용자가 실행할 때 실제 학습을 시작**합니다. 아래는 첫 번째 학습 시드 11의 네 조건입니다.

```powershell
python -m research.train --config configs/base.json --max-depth 2 --seed 11
python -m research.train --config configs/base.json --max-depth 3 --seed 11
python -m research.train --config configs/base.json --max-depth 4 --seed 11
python -m research.train --config configs/base.json --max-depth 5 --seed 11
```

같은 시드로 다른 조건을 학습해도 이전 조건의 가중치를 이어받지 않습니다. 22,33,44,55에도 반복합니다. 전체 실행 명령만 먼저 확인하려면:

```powershell
python -m research.sweep --config configs/base.json --phase train
```

총 20개 실험을 **실제로 순차 실행**하려면:

```powershell
python -m research.sweep --config configs/base.json --phase train --execute
```

기존 실행 폴더가 있으면 새 학습은 덮어쓰지 않고 중단합니다. 같은 독립 실험의 중단된 예산만 재개하려면:

```powershell
python -m research.train --config configs/base.json --max-depth 2 --seed 11 --resume
```

Ctrl+C는 현재 전이를 마무리한 뒤 저장합니다. 강제 종료되면 마지막 체크포인트까지만 재개됩니다. 체크포인트에는 현재 에피소드의 섞기 seed와 실행 행동, 모델/타깃/optimizer/replay/난수 상태를 저장합니다. 설정·환경·연구 코드가 저장 당시와 다르면 재개를 거부합니다. 완료된 예산에 추가 학습하여 다른 조건과 예산이 달라지는 재개는 허용하지 않습니다.

## 6. 동일 평가셋으로 평가

예를 들어 첫 모델을 평가하려면:

```powershell
python -m research.evaluate --config configs/base.json --run artifacts/fixed_max_depth_v1/runs/d2/seed11
```

이 한 명령으로 랜덤 워크 1~8 및 고유 상태 전수 평가를 모두 수행합니다. 모든 조건을 평가하려면:

```powershell
python -m research.sweep --config configs/base.json --phase evaluate --execute
```

평가는 CPU greedy `argmax Q`만 사용합니다. 동률은 인덱스가 작은 행동을 선택하며 ε 탐험·행동 마스킹·Beam/A* 탐색은 없습니다. 고정 checkpoint를 읽고 가중치를 업데이트하지 않습니다. 반복 상태를 발견해도 조기 종료하지 않고 성공 또는 공통 30회 제한까지 진행합니다.

기본적으로 스텝 예산을 끝낸 모델만 평가합니다. 디버깅 중간 모델은 `--allow-partial`로 명시할 수 있으나 비교 보고서에서 제외합니다. 같은 checkpoint/suite 평가가 이미 있으면 덮어쓰기를 거부합니다.

기록하는 지표:

- `success_rate`: 해당 깊이 평가 상태 중 성공 비율.
- `mean_solution_steps`: **성공한 경우만** 평균 회전 수. 전부 실패하면 null이며 0으로 대체하지 않습니다.
- `mean_steps_taken`: 실패 포함 실제 행동 수 평균.
- `repeat_action_count`: 직전과 똑같은 행동을 선택한 횟수. 예: U,U,U는 2회.
- `immediate_inverse_count`: 직전 행동의 역회전 선택 횟수.
- `state_revisit_count`: 초기 상태 포함 과거 방문 상태로 다시 도달한 횟수. 예: 다른 면이 섞인 상태에서 U를 8번 돌리면 5회.
- 사례별 성공 여부, 실제 행동 목록, 알려진 최단 거리(없으면 null).

## 7. 평균·신뢰구간·그래프·비교표

```powershell
python -m research.report --config configs/base.json
```

완료된 평가 파일이 없으면 결과를 만들어 내지 않고 오류를 표시합니다. 기본적으로 4개 최대 깊이 × 5개 학습 시드가 모두 있어야 합니다. 중간 정리는 `--allow-missing`을 명시하며 실제 시드 수와 누락 조건을 기록합니다.

- `comparison.csv`: 최대 학습 깊이 × 평가 깊이 × 지표별 평균 및 95% Student t 신뢰구간.
- `per_seed.csv`: 시드별 원래 평가 요약.
- `paired_differences.csv`: 같은 학습 시드 번호를 짝지어 최대 깊이 2 대비 성공률 차이와 신뢰구간.
- `common_ood.csv`: 모든 학습 조건 밖인 **공통 평가 깊이 6~8**의 성공률 macro 평균. 조건마다 다른 평가 범위를 평균 내서 비교하는 혼동을 피합니다.
- `sampled_success_rate.png/.pdf` 등: 성공률·성공 시 평균 해결 회전 수·상태 재방문 그래프. BFS 전수 결과는 `exhaustive_...`로 별도 생성합니다.
- `report_metadata.json`: 누락 조건·데이터셋 해시·해석 제한.

CI의 반복 단위는 **독립 학습 시드**입니다. 같은 seed 모델의 1,000개 상태를 독립 학습 반복 1,000회로 취급하지 않습니다. `mean ± t(0.975,n-1)*sd/sqrt(n)`을 사용하고 n=1이면 CI를 계산하지 않습니다. 5회 반복의 CI는 불확실하며, 상태 표본 추출 오차를 포함한 CI는 아닙니다. 모든 seed 결과가 같으면 seed 변동 CI가 0폭일 수 있습니다. 성공 조건부 회전 수는 성공이 있는 seed만 기여하고 기여 seed 수를 따로 표시합니다. 비율의 t CI는 0~1 밖으로 나갈 수 있으며 CSV 값은 보존하고 그래프 축만 0~1로 제한합니다. 다중 비교 유의성 검정은 포함하지 않습니다.

## 8. 저장 위치

모든 상대 경로는 이 연구 폴더 기준입니다.

```text
rubiks_research/
  configs/base.json
  data/eval_v1.json
  artifacts/fixed_max_depth_v1/
    runs/d2/seed11/
      config.json              # 실제 공통 학습 설정
      manifest.json            # 코드/환경/초기화 해시와 버전
      status.json              # 예산 소진 여부와 깊이별 에피소드 수
      checkpoints/latest.pt    # 완전한 학습 상태
      tensorboard/             # TensorBoard 이벤트
      episodes.jsonl           # 에피소드 보상·성공·깊이
      progress.jsonl           # 스텝·손실·epsilon
      evaluations/<suite_hash>_step200000/
        cases.jsonl
        summary.json
    runs/d3/seed11/ ...
    reports/<suite_hash>/       # 실제 평가 후 생성
```

TensorBoard 실행:

```powershell
python -m tensorboard.main --logdir artifacts/fixed_max_depth_v1/runs
```

## 9. 기존 3D 뷰어 연결(선택)

연구 폴더가 기존 프로젝트 바로 아래에 있을 때 기존 프로젝트 폴더에서 실행합니다. 새 연구 checkpoint는 과거 `agent.py`와 형식이 다르므로 전용 adapter를 사용합니다.

```powershell
$env:CUBE_RESEARCH_CHECKPOINT = "rubiks_research/artifacts/fixed_max_depth_v1/runs/d2/seed11/checkpoints/latest.pt"
python viewer_3d.py --policy rubiks_research.research.viewer_agent:choose_action
```

기존 뷰어의 시연 시작 버튼은 여전히 새 큐브를 섞는 동작입니다. 연구 평가기는 그 버튼과 무관하며 저장된 동일 상태를 사용합니다. 논문/과제의 정량 결과는 `research.evaluate`로 측정하세요.

## 10. 학습 전 확인과 검증 범위

1. `python -c "import torch,numpy,tensorboard,scipy,matplotlib; print(torch.__version__)"`가 성공하는지 확인합니다.
2. 전체 단위 테스트와 `research.prepare` 검증을 실행합니다. 선택 사항인 기존 Gymnasium 검사만 미설치 시 건너뜁니다.
3. 네 조건과 다섯 시드 모두 **같은 설정 파일·예산·보상·환경 코드**인지 확인합니다. 수정하면 새 experiment/artifacts_root/suite_path로 실험을 분리합니다.
4. 장치·Python·PyTorch 버전을 기록합니다. 초기 실행 폴더에 과거 체크포인트가 있다고 가정하지 않습니다.
5. `research.sweep --phase train`으로 20개 명령을 먼저 확인한 뒤 사용자가 직접 실행합니다.

개발 검사는 짧은 환경/단위 테스트만 수행합니다. DQN은 테스트에서 소형 네트워크의 몇 차례 optimizer 업데이트만 검증하고 실제 연구 학습 루프는 실행하지 않습니다. TensorBoard 파일도 임시 폴더에서 단일 테스트 scalar로 확인합니다. 실험 성공률/학습 완료 주장은 실제 결과가 생기기 전에는 하지 않습니다.

구현 참고: [PyTorch DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html), [TensorBoard](https://docs.pytorch.org/docs/2.15/tensorboard.html), [SciPy Student t](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html).
