# 기존 모델 추가 학습 / 전체 학습 재개

이 ZIP의 Python 파일을 기존 `cube_env.py`, `viewer_3d.py`가 있는 폴더에 복사하세요. 같은 이름의 학습 파일은 교체합니다. 기존 `runs` 폴더와 `.pt` 파일은 그대로 둡니다. 현재 실행 중인 이전 버전 학습이 있다면 저장 완료 후 종료한 다음 교체하세요.

## 1. 지금 저장한 모델을 불러와 2회 섞기부터 추가 학습

```powershell
python train.py --init-from runs/latest.pt --start-scramble 2 --max-scramble 3 --episodes 20000 --output runs_continued
```

기존 모델이 배운 가중치를 불러와 2회 섞기부터 시작합니다. 2회 개발 평가 성공률이 90% 이상이면 3회로 올라갑니다. 짧은 섞기도 20% 비율로 혼합합니다.

이전 파일에는 가중치만 있으므로 과거 경험 저장소, optimizer, 탐험 진행도는 복구할 수 없습니다. 이 항목들은 새로 시작하지만 모델의 가중치는 유지됩니다. 기존 1회 섞기 지식의 보존을 보장하지 않으므로 별도 평가로 확인하세요. 이전 `runs` 파일은 수정하지 않고 새 결과는 `runs_continued`에 저장합니다. 해당 출력 폴더에 이미 학습이 있으면 새 실행은 거부합니다.

## 2. 앞으로는 학습 상태 전체를 저장

수정본은 평가 주기마다(기본 250 에피소드), 정상 완료 시, Ctrl+C로 중단할 때 다음 파일을 저장합니다.

- `latest.pt`: 평가·3D 시연용 모델 가중치. 기존 뷰어와 호환.
- `training.pt`: 학습 재개용. 가중치·타깃 네트워크·optimizer·경험 저장소·난수 상태·에피소드 번호·난이도·탐험 진행도 포함.
- `best_depth_N.pt`: 각 난이도에서 개발 평가 성공률이 가장 높았던 모델 가중치.
- `training.csv`: 에피소드별 학습 기록.

Ctrl+C를 누르면 현재 에피소드나 평가를 마무리한 뒤 저장합니다. `Saved episode=...: latest.pt + training.pt`가 표시될 때까지 기다리세요. 창을 강제로 닫거나 시스템이 종료되면 마지막으로 저장 완료된 `training.pt`에서 재개합니다.

## 3. 중단한 지점에서 재개

```powershell
python train.py --resume runs_continued/training.pt --episodes 10000
```

`--episodes 10000`은 기존 횟수에 **추가로** 10000회를 학습한다는 뜻입니다. 출력 폴더를 생략하면 체크포인트가 있는 폴더를 그대로 사용하고 로그를 이어 씁니다. 체크포인트 이후의 미저장 CSV 기록은 제거해 중복 에피소드를 방지합니다.

난이도 상한만 늘리려면 다음처럼 실행합니다. 저장된 현재 난이도부터 시작하여 다음 개발 평가에서 기준을 만족하면 올라갑니다.

```powershell
python train.py --resume runs_continued/training.pt --max-scramble 4 --episodes 10000
```

재개 시 seed, batch 크기, 최대 행동 수, 평가 주기 등은 파일의 설정을 복원합니다. 이 설정을 다른 값으로 지정하면 오류를 표시합니다. 최대 섞기 상한은 늘릴 수 있습니다. 모델 구조·환경 회전 순서·보상은 저장 당시와 같게 유지하세요. 장치나 라이브러리 버전이 달라지면 계산 결과가 완전히 같지는 않을 수 있습니다.

## 4. 평가와 3D 시연

```powershell
python evaluate.py --checkpoint runs_continued/latest.pt --scramble 1
python evaluate.py --checkpoint runs_continued/latest.pt --scramble 2
python evaluate.py --checkpoint runs_continued/latest.pt --scramble 3
```

PowerShell에서 새 가중치 위치를 지정하고 뷰어를 실행합니다. 3D 화면의 섞기 횟수도 원하는 평가 난이도로 설정하세요.

```powershell
$env:CUBE_CHECKPOINT = "runs_continued/latest.pt"
python viewer_3d.py --policy agent:choose_action
```

`training.pt`는 학습 재개 전용입니다. 평가와 뷰어에는 `latest.pt` 또는 `best_depth_N.pt`를 사용하세요. 모델 변경 후에는 뷰어를 재실행하세요.

## 5. 검증

기존 폴더에 합친 뒤 다음 명령으로 검사할 수 있습니다.

```powershell
python -m unittest test_training -v
```

테스트는 인코딩·가중치 저장/복원, 성공과 시간 제한의 bootstrap 처리, 이전 가중치 호환성, optimizer 업데이트 이후 전체 상태 저장/복원과 다음 에피소드 결과의 일치를 검사합니다. PyTorch가 없으면 테스트를 건너뜁니다.

배포 전 Python 구문 검사를 완료했습니다. 제작 환경에서는 PyTorch 실행 검증을 완료하지 못했습니다.

참고: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
