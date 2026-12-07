# 발표 자료 출처와 검증 기록

작성일: 2026-12-07 (Asia/Seoul)
추가 학습/가중치 업데이트 없이 저장된 코드, 설정, 체크포인트 메타데이터와 평가 CSV를 사용했습니다.
공통 테스트셋 SHA256: 7a517c1196d1bd83e465ccd272ef33c00285c40ce4d41ec62bdcd1c7c0588c3f
최종 모델은 원래 정한 100만 스텝입니다. 중간 테스트 비교와 관측 최고점은 사후 진단이며 체크포인트 선택에 사용하지 않았습니다.
성공률은 unique_walk 깊이별 비율의 학습 시드 평균(n=3)입니다. BFS 별도 평가를 동일 분모에 합치지 않았습니다.
본문의 선 그래프는 실제 체크포인트를 연결한 것으로, 사이 시점의 새 측정값을 생성하지 않았습니다.
95% 신뢰구간은 학습 시드 3개의 표본 표준편차와 자유도 2의 t 분포로 계산한 원래 CSV 값을 사용했습니다.
각 그래프는 기존 결과 CSV에서 다시 만든 편집 가능한 PowerPoint 차트이며 값과 Source note를 내장합니다.
원래 PNG를 손상시키거나 변경하지 않았습니다. 슬라이드별 차트는 아래 CSV 필터에 대응합니다.

## 슬라이드 1: 3×3×3 루빅스 큐브 해결에서 학습 난이도와 커리큘럼 전략이 DQN의 성능 및 안정성에 미치는 영향
- C:\Users\user\Desktop\강화학습\project\project_handout.pdf (5쪽: 첫 슬라이드 학번/이름/GitHub 요구)
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv

## 슬라이드 2: 같은 큐브에서도 학습할 상태의 분포는 달라진다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\cube_env.py
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\engine.py

## 슬라이드 3: 학습 난이도와 순서 전략을 나누어 비교한다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\config.yaml
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\direct4_control\config.yaml

## 슬라이드 4: 큐브 환경은 324차원 입력과 12개 행동으로 구성한다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\cube_env.py
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\environment.py
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\dqn.py

## 슬라이드 5: 기본 DQN은 저장한 경험과 타깃 네트워크로 학습한다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\dqn.py
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\engine.py
- Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature 518, 529–533. https://doi.org/10.1038/nature14236

## 슬라이드 6: 모든 모델에 같은 100만 환경 스텝 예산을 적용한다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\config.yaml
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\direct4_control\config.yaml
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\engine.py

## 슬라이드 7: 학습 설정과 평가 상태를 고정해 비교한다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\config.yaml
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\direct4_control\config.yaml
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\provenance.json

## 슬라이드 8: 최종 4회 성공률은 Direct-4에서 90.60%였다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv
- 네이티브 차트 1: C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv; label별 step=1000000, unique_walk, depth1~10, success_rate mean

## 슬라이드 9: Direct-10은 후반에 기존 해결 능력을 잃었다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\per_seed_depth_metrics.csv
- 네이티브 차트 1: C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv; Direct-10, 100k~1M, unique_walk depths1/4/6, success_rate mean

## 슬라이드 10: 붕괴와 함께 정답 행동의 순위가 악화됐다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\checkpoint_analysis_runs\verified_001\report_001\one_move_q_all_checkpoints.csv
- 네이티브 차트 1: C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\checkpoint_analysis_runs\verified_001\report_001\one_move_q_all_checkpoints.csv; direct seed42,12state means, q_correct/q_max/exact_correct_return
- 네이티브 차트 2: C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\checkpoint_analysis_runs\verified_001\report_001\one_move_q_all_checkpoints.csv; direct seed42,12state correct_rank mean

## 슬라이드 11: Direct-4는 초기 상승 후 성능을 유지했다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\overall_mean_std_ci.csv
- 네이티브 차트 1: C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv; Direct-4, all ten steps, unique_walk depths4/6/8, success_rate mean

## 슬라이드 12: Curriculum은 일부 기존 해결 능력을 잃었다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\checkpoint_analysis_runs\verified_001\retention_001\same_state_reference_to_final.csv
- 네이티브 차트 1: C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv; Curriculum-10 stage-end steps200/400/600/800/1000k, unique_walk depth4

## 슬라이드 13: 학습 범위 밖 성공은 관측했지만 깊은 상태에는 제한적이다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv
- 네이티브 차트 1: C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv; final1M, unique_walk depth11~15, success_rate mean

## 슬라이드 14: 최종 성능 차이는 학습 난이도와 함께 해석해야 한다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\per_seed_depth_metrics.csv

## 슬라이드 15: 원인 분리와 더 넓은 일반화 검증은 남은 과제다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\provenance.json
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\dqn.py
- C:\Users\user\Desktop\강화학습\project\project_handout.pdf (6~8쪽)

## 슬라이드 16: 학습 난이도와 상태 분포를 함께 설계해야 한다
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\overall_mean_std_ci.csv
- Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature 518, 529–533. https://doi.org/10.1038/nature14236
- Bengio et al. (2009). Curriculum Learning. ICML. https://icml.cc/2009/papers/119.pdf
- C:\Users\user\Desktop\강화학습\project\project_handout.pdf

## 과제 명세 대응
- 문제 정의/환경(25점): 슬라이드 2~4
- 알고리즘/실험 설계(30점): 슬라이드 5~7
- 결과 분석/해석(30점): 슬라이드 8~15
- 보고서/코드/GitHub(15점): 표지 입력란, 실행 설명서, 저장 모델 다운로드 링크 제출 전 확인
- 개인 프로젝트 기준으로 작성했습니다. 이름/학번/GitHub는 확인되지 않아 요청대로 편집 가능한 입력란을 남겼습니다.
- 과제 명세의 코드 및 학습 모델 공개/README 링크 요건은 실제 GitHub 게시 후 사용자가 확인해야 합니다.

## 수치와 원인 해석
- Direct-4 최종 우위는 이번 고정 평가 조건의 평균 결과이며 모든 깊이/모든 실험에 대한 우월성을 뜻하지 않습니다.
- Curriculum의 19.17%p 감소는 40만과 최종의 동일 4회 상태 비교입니다.
- Q 진단 그림은 seed42의 1회 12상태 평균입니다. 세 학습 시드 평균 그래프와 구분했습니다.
- Q 과대평가와 반복 행동은 동반 현상으로 관측했으며 유일한 붕괴 원인이라고 단정하지 않았습니다.
- Direct-4/Curriculum-10 비교는 학습 범위도 다릅니다. Direct-10/Curriculum-10 비교도 순서와 누적 노출 분포를 완전히 분리하지 못합니다.
- 학습 범위 밖은 생성 길이 기준입니다. 최단 거리 기준 일반화나 학습 상태와의 완전한 비중복을 주장하지 않습니다.

## 읽은 원본 파일의 SHA256
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\mean_std_ci_by_depth.csv
  SHA256: 21b2d5b10cac1fc1231380fcec09035d59c87372bc1cb72a7d18f9c3c456536f
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\per_seed_depth_metrics.csv
  SHA256: 428ac4f451fdffd9cf38042aa69e7a523f09bbd54ff18b4681f78c017e5d8b97
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\per_seed_overall.csv
  SHA256: 8aaebf04bfd459ae4f6e75bb8a76607bc004172106e99eaf3bb83a75716516e4
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\overall_mean_std_ci.csv
  SHA256: 88059b5b57d3ee6f2d2f41bdc2748e7d4e2ba09ec56b75c2dfaca8c4486f2893
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\late_per_seed_changes.csv
  SHA256: c034c6764fe36e41a6410a9ffeb5ee26d372a48f05893a9542f034cbb06a793d
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\analyses_direct4\comparison_001\provenance.json
  SHA256: 80fdf320b539a94f32a511451e86f5cc159e90537a41c3b7413ad8f05bab6d63
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\checkpoint_analysis_runs\verified_001\report_001\one_move_q_all_checkpoints.csv
  SHA256: 69b07eb6ce1a79f2d92cd41d152714d07d1f2c4ddaba695acb9d5896ab83efc7
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\checkpoint_analysis_runs\verified_001\retention_001\same_state_reference_to_final.csv
  SHA256: badd27c5fb1c002294356aba6a2ea98141139a0b2e7f4c3631c1f773d1287e21
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\config.yaml
  SHA256: 2effca59a69d071aa07c932fc8fad7fab8ddeb9b447d75fdeac0b81f7f3b4304
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\direct4_control\config.yaml
  SHA256: 608c6a61145daef205f12f46051b876b5ecf642d39c52727a6241a1dc873c8fe
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\dqn.py
  SHA256: 59cd4a2c6f4a6db3ecc9ae208388e7f31063216ea6a220d18a90d75d86d8fc52
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\engine.py
  SHA256: 7da36d92b5f7d9678e8cb8ba07dc9e33764ce5302e2275788a280157ecba8622
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\environment.py
  SHA256: dadda4c59e847642f492f744ef9aa618a02521e03b37dbbb2c76926d4dfddd94
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\lab\evaluate.py
  SHA256: dafb99b80c8c40b422b286cabeb841e9239897a54cb175ba1ed570abef1a05ff
- C:\Users\user\Desktop\강화학습\project\rubiks_cube_3d\curriculum_research\cube_env.py
  SHA256: 232d33917704bf1116baac188ebdb35254ad6226031cbc40b8865a6351aedc20
- C:\Users\user\Desktop\강화학습\project\project_handout.pdf
  SHA256: a71ba25d4f04bf295ec8b00d837b481a65d0558cd51520c979a6750bb4889be0