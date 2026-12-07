# 기존 DQN 체크포인트의 사후 성능 분석

이 도구는 저장된 모델만 평가합니다. 학습 엔진이나 optimizer를 생성하지 않고,
가중치, 학습 설정, 보상, 기존 체크포인트와 기존 평가 결과를 수정하지 않습니다.
`lab` 밖에 별도 패키지를 두어 기존 학습 소스 식별값을 유지했습니다.
기존 `lab`, `diagnostics`, `cube_env`를 가져오므로 curriculum_research에서 실행합니다.

## 이번에 완료한 분석

- Direct/Curriculum × 시드 22/42/123 × 10만~100만, 10만 간격: 60개 모델.
- latest.pt 6개는 100만 모델의 별칭. 파일 66개, 실제 평가 대상 60개.
- 요청된 20/40/60/80/100만 시점은 모두 존재하며 실제 저장된 global_step과 일치.
- 각 모델은 동일한 기존 최종 테스트셋 14,320개를 Greedy, 최대 100행동으로 평가.
- 주 분석 unique_walk: 깊이 1은 12개, 2는 114개, 3~15는 각각 1,000개(총 13,126개).
- BFS 최단거리 shell 1/2/3의 12/114/1,068개는 별도 지표로 기록(총 1,194개).
- 평가셋 seed=900001, 개발셋 seed=800001. 학습 시드와 구분.
- 테스트셋 SHA256: 7a517c1196d1bd83e465ccd272ef33c00285c40ce4d41ec62bdcd1c7c0588c3f
- 개발셋을 테스트셋과 합치지 않았습니다. 이번 테스트의 중간 모델 비교는 사후 진단이며,
  이를 이용한 체크포인트 선택/하이퍼파라미터 결정은 하지 않았습니다. 원래 최종 모델은 100만입니다.

## 실행 (Windows PowerShell)

기존 PyTorch 실행 환경을 선택한 다음:

```powershell
cd 'C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research'
python -m checkpoint_analysis.run --output checkpoint_analysis_runs/analysis_002
```

이 명령은 평가만 합니다. 이미 완료한 결과는 `checkpoint_analysis_runs/verified_001`에 있습니다.
재실행이 꼭 필요하지 않으면 CSV/PNG부터 확인하면 됩니다.
요청한 다섯 시점만 평가하려면:

```powershell
python -m checkpoint_analysis.run --output checkpoint_analysis_runs/five_points_002 --steps 200000 400000 600000 800000 1000000
```

`run`은 동일 식별값의 새 분석 디렉터리에 한해 중단된 분석을 이어갈 수 있습니다.
report/validate/retention은 기존 출력 디렉터리가 있으면 중단합니다. 새 번호를 사용하세요.
수치 재현을 위해 CPU, 기존 deterministic 설정과 원래 행동 순서를 사용합니다.
기본값은 결정적 정책 캐시와 배치 추론입니다. 실제 100회 행동을 순차 수행하며 루프를
외삽하지 않습니다. 배치 Q값이 근접하면 원래 단일 상태 Greedy로 재확인합니다.
완전 단일 상태 방식이 필요하면 `--backend scalar`를 사용합니다(더 느림).

새 평가 결과로 표/그래프 생성:

```powershell
python -m checkpoint_analysis.report --inputs checkpoint_analysis_runs/analysis_002 --output checkpoint_analysis_runs/report_002
python -m checkpoint_analysis.validate --inputs checkpoint_analysis_runs/analysis_002 --output checkpoint_analysis_runs/validation_002
python -m checkpoint_analysis.retention --inputs checkpoint_analysis_runs/analysis_002 --output checkpoint_analysis_runs/retention_002
```

다섯 시점만 평가한 결과는 `report --allow-partial`로 명시적으로 부분 보고서를 만듭니다.
이번 완료 결과(짝수/홀수 10만 시점을 분리 실행)의 그래프만 다시 만들려면:

```powershell
python -m checkpoint_analysis.report --inputs checkpoint_analysis_runs/verified_001/even_001 checkpoint_analysis_runs/verified_001/odd_001 --output checkpoint_analysis_runs/report_003
```

학습을 전혀 하지 않는 신규 단위 테스트:

```powershell
python -B -m unittest discover -s checkpoint_analysis_tests -v
```

필요 라이브러리: 기존 torch/numpy/PyYAML + matplotlib/scipy. 분석 검증 환경은
torch 2.15.0+cpu, numpy 2.5.5이며, scipy는 시드 간 t 신뢰구간 계산에 사용했습니다.
라이브러리가 이미 있으면 설치를 반복할 필요가 없습니다.

## 결과 파일

`checkpoint_analysis_runs/verified_001/` 아래:

- `even_001/checkpoint_inventory.csv`: 전체 66파일의 실제 step, 설정/가중치/소스 식별값.
- `even_001/models`, `odd_001/models`: 모델별 summary.json, one_move_q.csv,
  cases.jsonl.gz(실제 행동열), outcomes.npz(고정 case ID별 성공 여부).
- `report_001/per_seed_depth_metrics.csv`: 성공률, 성공 시 회전 수, 재방문/역회전/timeout 비율.
- `report_001/per_seed_overall.csv`: 동일 깊이 가중 macro 및 상태 수 가중 micro를 구분.
- `report_001/mean_std_ci_by_step_depth.csv`: 시드 평균, 표본 표준편차, 95% t 신뢰구간.
- `report_001/paired_seed_success_differences.csv`: 같은 학습 시드의 방법 간 차이.
- `report_001/curriculum_same_state_losses_gains.csv`: 인접 단계의 같은 상태별 상실/획득.
- `retention_001/same_state_reference_to_final.csv`: 최초 해당 깊이 학습 단계→최종의 상태별 상실/획득.
- `report_001/observed_peaks_and_final_gaps.csv`: 관측 최고점과 최종 차이(모델 선택에 사용하지 않음).
- `report_001/collapse_intervals.csv`: 시드/깊이별 첫 0% 구간 및 가장 큰 관측 하락 구간.
- `report_001/one_move_q_all_checkpoints.csv`: 12개 1회 상태의 정답Q/선택Q/순위/정확 반환값 차이.
- `report_001/*.png`: PPT용 PNG 11개. 실측점만 포함하며 선은 점을 잇는 안내선입니다.
- `validation_001/validation.json`: 60×36개 canonical 평가 일치, 66파일 보존 확인.
- `ANALYSIS_REPORT_KO.txt`: 결과 해석, 제한, 후속 실험 우선순위.
- `VALIDATION.json`: 이번 분석의 검증 요약.

## 지표 및 해석 제한

재방문은 시작 상태를 포함해 이미 본 상태에 다시 도달한 행동 수/전체 행동 수입니다.
즉시 역회전은 서로 역인 인접 행동 쌍/전체 인접 행동 쌍입니다. 인접 행동이 없는 경우
값은 공란입니다. 최대 행동에서도 완성하면 성공이며, 미완성으로 100회 도달한 경우만 timeout입니다.
성공이 없는 모델의 성공 시 평균 회전 수는 공란이며 0회로 만들지 않습니다.
서로 다른 표본 수의 walk 깊이와 BFS shell을 한 분모에 섞지 않습니다.

올바른 역회전은 즉시 종료하므로 정확한 Q값은 1입니다. 이 값과 예측 Q의 차이는 알려진
가치 오차입니다. 틀린 행동의 Q에서 즉시 보상 -0.01만 뺀 값을 전체 가치 오차로 해석하면
안 됩니다. Q는 이후 할인된 보상도 포함합니다.

학습 시드가 3개뿐이므로 신뢰구간은 불확실성이 큽니다. 고정 평가 상태 수가 많아도
학습 시드 수가 늘어난 것은 아닙니다. 구간은 원시 t 구간이며 0~1 밖으로 나갈 수 있습니다.
학습 범위 밖 일반화는 섞기 생성 길이 기준입니다. 최단 해결 거리가 같은 길이라는 뜻은 아닙니다.
체크포인트가 10만 간격이므로 붕괴의 정확한 발생 순간이나 유일한 인과 원인을 밝히지는 못합니다.

## 추가 실험 계획 (이번에는 실행하지 않음)

현 자료의 서술적 방법 비교에는 새 학습이 필수는 아닙니다. 난이도 효과를 분리하려면
현재 설정의 Direct-4가 우선인 추가 통제 실험입니다. epsilon 변경과 Double DQN은
각 가설을 검증하는 별도 선택 실험입니다. 세 실험을 모두 해야 현 결과를 보고할 수 있는 것은 아닙니다.
모든 새 실험은 새 저장 루트와 개발 평가셋으로 계획해야 합니다.
기존에 준비된 Direct-4 / 느린 epsilon 설정 파일도 이번 작업에서 실행하지 않았습니다.
