# 3D 큐브 실행과 모델 시연

## 1. 실행

압축을 풀고 이 폴더에서 다음 명령을 실행하세요.

```powershell
python viewer_3d.py
```

Python 3.10 이상과 Tkinter가 필요합니다. 일반적인 Windows Python 설치에는 Tkinter가 포함됩니다. `No module named tkinter` 오류가 나오면 Python 설치 수정에서 Tcl/Tk 항목을 추가하세요. 이 화면에는 NumPy, Gymnasium, PyTorch 또는 인터넷 연결이 필요하지 않습니다.

## 2. 화면 조작

- 마우스 왼쪽 버튼 드래그: 큐브 시점 회전.
- 마우스 휠: 확대·축소.
- U, U', …, B': 해당 면을 90도 회전. 애니메이션 동안 다른 수동 회전 입력은 무시합니다.
- 새로 섞기: 완성 상태부터 지정한 횟수의 섞기를 애니메이션으로 재생.
- 기록으로 복원: 시작부터 실행한 회전 기록의 역순·역회전을 재생. 학습된 해결기가 아닙니다.
- 완성 상태로 초기화: 실행 중인 재생을 취소하고 완성 상태로 돌아갑니다.
- 무작위 정책 시연: 새로 섞은 에피소드에서 무작위 행동을 선택해 최대 100회 실행. 해결을 보장하지 않습니다.
- 일시정지 / 계속: 회전 도중에도 정지·재개.
- 재생 중지: 대기 행동을 취소하고 진행 중인 회전만 마무리.
- 회전 시간: 이후 회전부터 애니메이션 속도 변경.

색상은 U 흰색, D 노랑, L 주황, R 빨강, F 초록, B 파랑입니다. 화면 오른쪽에 현재 행동, 모델 스텝 수, 보상을 표시합니다.

## 3. 코드가 나뉜 이유

`cube_env.py`는 상태와 합법적인 회전, 보상만 담당합니다. 기존 RL 환경은 그대로 사용합니다.

`view3d.py`는 작은 큐브 26개와 스티커 54개의 3D 좌표를 만들고 원근 투영합니다. 회전층의 큐브 몸체와 스티커를 함께 돌립니다. 실제 3D 좌표를 Tkinter Canvas에 그리는 소프트웨어 렌더링이므로 GPU 게임 엔진은 아닙니다. 깊이 순서로 면을 그리는 간단한 방식이며 교차면이 생기는 중간 회전 각도에서 일부 가림 표현은 근사입니다.

`viewer_3d.py`는 버튼·카메라·재생을 담당합니다. 애니메이션 중에는 논리 상태를 유지하고, 90도 회전이 끝나면 수동 모드에서 `Cube.move`, 정책 모드에서 `CubeEnv.step`을 한 번 호출합니다. 완료 때마다 정수 좌표의 새 상태로 다시 그려 누적 좌표 오차를 방지합니다.

## 4. 학습된 모델 연결

현재 포함된 `agent_example.py`는 **무작위 정책** 예제입니다. 연결 방식 확인은 다음 명령으로 합니다.

```powershell
python viewer_3d.py --policy agent_example:choose_action
```

콜백은 길이 54의 스티커 튜플만 입력받고, 행동 번호 0~11 또는 회전 이름을 반환합니다. 섞기 기록이나 info는 전달하지 않습니다. 모듈 이름은 `.py` 확장자를 제외합니다.

학습한 PyTorch 모델이 있다면 같은 폴더에 `agent.py`를 만들고 다음 패턴을 자신의 네트워크 구조·전처리·체크포인트 형식에 맞춰 작성하세요. 학습할 때 사용한 색 순서, 행동 순서, 입력 형태와 반드시 같아야 합니다. 다음 예시는 324개 원핫 입력을 사용하는 DQN을 가정합니다.

```python
import torch
import torch.nn.functional as F

# 자신이 학습에 사용한 네트워크 클래스를 불러옵니다.
from train import QNetwork

model = QNetwork()
model.load_state_dict(torch.load("cube_dqn.pt", map_location="cpu", weights_only=True))
model.eval()

@torch.inference_mode()
def choose_action(observation):
    x = torch.tensor(observation, dtype=torch.long)
    x = F.one_hot(x, num_classes=6).float().reshape(1, 324)
    q_values = model(x)
    return int(q_values.argmax(dim=1).item())
```

```powershell
python viewer_3d.py --policy agent:choose_action
```

위 `train.py`와 체크포인트는 자신의 학습 코드에서 제공해야 하며 이 패키지에는 포함되지 않습니다. 모델 시연 시작 버튼을 누르면 환경을 새로 섞고, 모델 선택 → 회전 → step → 다음 선택을 반복합니다. 학습은 화면 없이 진행하고 시연 때만 뷰어를 켜세요. 추론 콜백은 GUI와 같은 스레드에서 실행하므로 추론이 오래 걸리는 모델은 행동 선택 사이에 화면이 잠시 멈출 수 있습니다.

## 5. 검증

```powershell
python -m unittest -v
```

기존 큐브 테스트에 더해 12개 회전 애니메이션 끝점의 위치·방향·스티커 색이 논리 회전과 일치하는지 확인합니다. GUI 컨트롤러의 회전 재생·복원·정책 종료·일시정지도 화면 없이 검사합니다. 사용자 PC의 실제 Tk 창 표시와 마우스 조작은 실행 후 확인해야 합니다.
