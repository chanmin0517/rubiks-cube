# 개인 강화학습 프로젝트: 3×3×3 루빅스 큐브

Python 3.10 이상. 기본 환경은 표준 라이브러리만 사용합니다. 이 프로젝트는 큐브 시뮬레이터이며 학습된 해결기는 포함하지 않습니다.

3D 화면은 `python viewer_3d.py`로 실행합니다. [3D 실행·조작·모델 연결 안내](README_3D.md)를 참고하세요.

## 1. 먼저 실행하기

이 폴더에서 터미널을 열고 실행합니다. Windows에서 `python`이 인식되지 않으면 설치된 Python의 `py` 명령을 사용할 수 있습니다.

```powershell
python demo.py
python -m unittest -v
```

데모는 5번 섞은 뒤 기록된 회전의 역순·역회전으로 복원합니다. 이 기록을 사용하는 것은 구현 검증용이며 RL 정책이 큐브를 푼 결과가 아닙니다.

## 2. 상태를 이해하기

`cube_env.py`의 `Cube`가 물리 큐브를 담당합니다. 상태는 길이 54의 불변 튜플이며 색 번호는 `U=0, D=1, L=2, R=3, F=4, B=5`입니다. 각 면에 9개씩 저장하고, 면을 바깥에서 정면으로 보았을 때 왼쪽 위부터 행 우선으로 읽습니다. 인덱스는 `면 번호*9 + 행*3 + 열`입니다.

전개도는 위 U, 가운데 L F R B, 아래 D입니다. U의 위쪽은 B, D의 위쪽은 F 방향입니다. 색은 고정된 면 이름으로 표시하며 실제 색상 배치는 선택할 수 있습니다.

임의로 54개 색을 섞으면 물리적으로 불가능한 상태가 생길 수 있습니다. 이 구현은 완성 상태에 합법적인 면 회전만 적용합니다. 임의 상태를 불러오는 API와 합법성 검사기는 제공하지 않습니다.

```python
from cube_env import Cube, inverse_moves

cube = Cube()
cube.move("R")
cube.move("R'")
assert cube.is_solved()
moves = cube.scramble(20, seed=42)
cube.apply(inverse_moves(moves))
assert cube.is_solved()
print(cube.render())
```

`Cube.reset()`은 완성 상태를 반환합니다. `Cube.scramble()`은 현재 상태에서 추가로 섞고, 회전 기록을 반환합니다.

## 3. 회전 원리

행동 번호는 `0:U, 1:U', 2:D, 3:D', 4:L, 5:L', 6:R, 7:R', 8:F, 9:F', 10:B, 11:B'`입니다. 기본 회전은 해당 면을 바깥에서 보았을 때 시계 방향 90도, `'`는 반시계 방향입니다. 180도 회전은 같은 행동을 두 번 적용합니다.

좌표축은 오른쪽 x, 위 y, 앞 z입니다. 각 스티커에 위치와 면의 바깥 방향을 함께 부여합니다. 회전 면에 속한 스티커의 두 벡터를 함께 90도 회전시키고, 이동한 좌표를 원래 인덱스로 변환합니다. 순열 12개를 최초 한 번 생성한 뒤 매 행동에서 재사용합니다. 따라서 면 내부 8개와 주변 띠 12개가 이동하고 중심은 고정됩니다.

## 4. 강화학습 환경 API

```python
from cube_env import CubeEnv

env = CubeEnv(scramble_length=3, max_steps=100)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(6)  # R
```

`reset`은 완성 상태에서 새로 섞고 스텝 수를 0으로 만듭니다. `options={"scramble_length": 1}`로 에피소드별 난이도를 변경할 수 있습니다. `seed`를 지정하면 같은 섞기를 재현합니다. 생략하면 기존 난수 흐름을 이어갑니다.

`step`은 관측, 보상, 성공 종료, 제한 종료, 추가 정보를 반환합니다. 완성하면 +1, 그 외에는 -0.01입니다. 최대 행동 수에 도달하면 `truncated=True`이며 마지막 행동으로 완성하면 성공을 우선합니다. `terminated or truncated` 이후에는 다시 `reset`해야 합니다. `is_solved()`로 현재 완성 여부를 확인합니다.

`info`의 `matched_stickers`는 진단용이며 최단 해결 거리나 보상으로 사용하지 않습니다. `scramble_moves`는 reset 시에만 제공되는 검증 기록입니다. 정책 입력으로 사용하면 정답 정보가 누출됩니다.

`scramble_length=0`은 완성 상태 점검용입니다. reset 자체는 종료 플래그를 반환하지 않으므로 학습에서는 1 이상을 사용하세요. 섞기는 직전 회전의 역회전과 같은 행동의 3연속을 금지합니다. 예를 들어 `U → U'`와 `U → U → U`는 금지하지만 `U → U`는 허용합니다. 역방향도 동일하게 적용하여 `U' → U' → U'`를 금지합니다. 다른 면을 돌리면 연속 횟수가 초기화됩니다. 이 규칙은 각 `scramble()` 호출 안에서 적용되며 모델의 해결 행동에는 제한을 걸지 않습니다. 섞기 길이는 랜덤 워크의 회전 수이며 최단 해결 거리와 같지 않습니다. 이 규칙으로도 다른 상쇄나 완성 상태 발생을 모두 배제하지는 않습니다. 큐브 상태를 균등하게 추출하는 방식도 아닙니다.

이 규칙은 학습·평가·3D 섞기에 공통 적용됩니다. 기존 모델 파일을 불러올 수 있지만 섞기 분포와 같은 seed의 결과가 이전 코드와 달라지므로, 이전 평가와 변경 후 평가는 구분해 기록하세요.

## 5. Gymnasium / PyTorch 연결

추가 라이브러리를 원하는 Python 환경에 설치합니다.

```powershell
python -m pip install -r requirements-optional.txt
python -m unittest -v
```

```python
from gym_adapter import RubiksCubeEnv
from gymnasium.utils.env_checker import check_env

env = RubiksCubeEnv(scramble_length=2, render_mode="ansi")
check_env(env, skip_render_check=True)
obs, info = env.reset(seed=42)  # numpy int64, shape (54,)
env.action_space.seed(42)       # 행동 샘플의 난수는 별도
while True:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        break
print(env.render())
env.close()
```

어댑터는 `gymnasium.Env`를 상속하고 `Discrete(12)` 행동 공간, `Box(0,5,(54,),int64)` 관측 공간을 제공합니다. 원본 환경과 관측값은 같지만 어댑터는 자체 난수 생성기를 통해 코어 seed를 만들므로 같은 숫자 seed가 두 구현에서 같은 섞기를 뜻하지는 않습니다.

PyTorch를 별도로 설치했다면 색 번호를 연속적인 수치로 취급하지 말고 원핫 인코딩을 사용할 수 있습니다.

```python
import torch
import torch.nn.functional as F

x = F.one_hot(torch.as_tensor(obs, dtype=torch.long), num_classes=6)
x = x.float().flatten()  # 54 × 6 = 324개 입력
network = torch.nn.Sequential(
    torch.nn.Linear(324, 256), torch.nn.ReLU(),
    torch.nn.Linear(256, 12),
)
action_scores = network(x)  # DQN이면 각 행동의 Q값
```

처음에는 1~2회 섞기부터 시작하고 고정된 평가 seed에서 성공률과 해결 행동 수를 측정하세요. 깊은 섞기의 희소 보상 학습은 어려우므로 난이도를 점진적으로 올리는 실험이 적합합니다. 이는 후속 실험 방향이며 현재 코드에는 학습 루프를 포함하지 않습니다.

## 6. 테스트가 확인하는 것

각 12개 행동의 역회전, 4회 반복, 100개 seed의 100회 섞기 복원, 면 내부 시계 방향, 독립 U/F 인접 띠 이동, 중심·색 개수 보존, 반대 면 교환 가능성, `R U R' U'` 6회 반복을 검증합니다. 환경에서는 재현성, 관측 보존, 성공/시간 제한/종료 후 호출, 잘못된 입력을 검사합니다. Gymnasium 설치 시 공식 환경 검사도 실행하며 미설치 시 해당 테스트만 건너뜁니다.

공식 API 참고: https://gymnasium.farama.org/api/env/

## 학습된 모델 다운로드

[최종 학습 모델 9개 다운로드](https://github.com/chanmin0517/rubiks-cube/releases/download/models-v1/rubiks_cube_dqn_final_models_v1.zip)

- 학습 방법: Direct-4, Direct-10, Curriculum-10
- 학습 시드: 22, 42, 123
- 학습량: 모델별 1,000,000 환경 스텝
- 중간 체크포인트를 제외한 최종 모델 9개 제공

코드를 새 폴더에 다운로드한 뒤, 저장소 최상위에 모델 ZIP을
압축 해제하세요. 기존 모델이 있는 폴더에는 덮어쓰지 마세요.

자세한 사용법은 ZIP 내부 MODEL_README.txt를 참고하세요.