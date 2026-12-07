"""Run: python viewer_3d.py [--policy agent:choose_action]."""
import argparse
import importlib
import random
import time
import tkinter as tk
from collections import deque
from tkinter import ttk, messagebox

from cube_env import ACTIONS, Cube, CubeEnv, action_index, inverse_moves
from view3d import scene


class CubeViewer:
    def __init__(self, root, policy=None):
        self.root = root
        self.policy = policy
        self.env = CubeEnv(scramble_length=3, max_steps=100)
        self.env.reset(options={"scramble_length": 0})
        self.queue = deque()
        self.history = []
        self.active = None
        self.policy_running = False
        self.paused = False
        self.yaw, self.pitch, self.zoom = -0.55, 0.42, 1.0
        self.last_drag = None
        root.title("루빅스 큐브 · 3D / RL")
        root.geometry("1060x760")
        root.minsize(850, 600)
        self.canvas = tk.Canvas(root, bg="#101827", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        panel = ttk.Frame(root, padding=18, width=260)
        panel.pack(side="right", fill="y")
        ttk.Label(panel, text="3D 루빅스 큐브", font=("맑은 고딕", 17, "bold")).pack(anchor="w")
        ttk.Label(panel, text="드래그: 시점 회전 · 휠: 확대\nU는 흰색, F는 초록색, R은 빨강").pack(anchor="w", pady=12)
        self.status = tk.StringVar(value="완성 상태 · 회전을 선택하세요")
        ttk.Label(panel, textvariable=self.status, wraplength=230).pack(anchor="w", pady=10)
        self.detail = tk.StringVar(value="")
        ttk.Label(panel, textvariable=self.detail, wraplength=230).pack(anchor="w", pady=6)
        grid = ttk.Frame(panel)
        grid.pack(fill="x", pady=10)
        for i, move in enumerate(ACTIONS):
            ttk.Button(grid, text=move, width=9, command=lambda m=move: self.manual(m)).grid(
                row=i // 2, column=i % 2, padx=3, pady=3)
        ttk.Label(panel, text="섞기 횟수 (1~100)").pack(anchor="w")
        self.length = tk.StringVar(value="5")
        ttk.Spinbox(panel, from_=1, to=100, textvariable=self.length, width=10).pack(anchor="w", pady=5)
        ttk.Button(panel, text="새로 섞기", command=self.scramble).pack(fill="x", pady=3)
        ttk.Button(panel, text="기록으로 복원 (검증용)", command=self.restore).pack(fill="x", pady=3)
        ttk.Button(panel, text="완성 상태로 초기화", command=self.reset).pack(fill="x", pady=3)
        ttk.Separator(panel).pack(fill="x", pady=12)
        label = "모델 시연 시작" if policy else "무작위 정책 시연 (미학습)"
        ttk.Button(panel, text=label, command=self.start_policy).pack(fill="x", pady=3)
        ttk.Button(panel, text="일시정지 / 계속", command=self.pause).pack(fill="x", pady=3)
        ttk.Button(panel, text="재생 중지", command=self.stop).pack(fill="x", pady=3)
        ttk.Label(panel, text="회전 시간 (초)").pack(anchor="w", pady=(10, 0))
        self.duration = tk.DoubleVar(value=0.4)
        ttk.Scale(panel, from_=0.1, to=1.2, variable=self.duration).pack(fill="x")
        ttk.Label(panel, text="복원은 회전 기록의 역순 재생입니다.\n학습된 해결 모델은 포함하지 않습니다.",
                  wraplength=230).pack(anchor="w", pady=14)
        self.canvas.bind("<ButtonPress-1>", self.drag_start)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.last_tick = time.perf_counter()
        self.tick()

    def get_length(self):
        try:
            length = int(self.length.get())
            if not 1 <= length <= 100:
                raise ValueError
            return length
        except ValueError:
            messagebox.showerror("섞기 횟수", "1부터 100까지 정수를 입력하세요.")
            return None

    def busy(self):
        return self.active is not None or bool(self.queue) or self.policy_running

    def manual(self, move):
        if not self.busy():
            self.paused = False
            self.queue.append(move)

    def reset(self):
        self.queue.clear()
        self.active = None
        self.policy_running = False
        self.paused = False
        self.history.clear()
        self.env.reset(options={"scramble_length": 0})
        self.status.set("완성 상태 · 회전을 선택하세요")
        self.detail.set("")

    def scramble(self):
        length = self.get_length()
        if length is None:
            return
        self.reset()
        self.queue.extend(Cube().scramble(length))
        self.status.set("섞기 재생 중")

    def restore(self):
        if self.busy():
            return
        self.paused = False
        self.queue.extend(inverse_moves(self.history))
        self.status.set("회전 기록으로 복원 중 · 학습 결과 아님")

    def start_policy(self):
        length = self.get_length()
        if length is None:
            return
        self.reset()
        # A new RL episode starts here; no scramble history is passed to policy.
        _, info = self.env.reset(options={"scramble_length": length})
        self.history = list(info["scramble_moves"])
        self.policy_running = not self.env.is_solved()
        self.status.set("모델 시연 중" if self.policy else "무작위 정책 시연 중 · 미학습")

    def pause(self):
        self.paused = not self.paused

    def stop(self):
        # Finish any in-flight turn so visual and logical state remain consistent.
        self.queue.clear()
        self.policy_running = False
        self.paused = False
        self.status.set("재생 중지 · 진행 중인 회전은 마무리합니다")

    def drag_start(self, event):
        self.last_drag = (event.x, event.y)

    def drag(self, event):
        if self.last_drag:
            x, y = self.last_drag
            self.yaw += (event.x - x) * 0.008
            self.pitch += (event.y - y) * 0.008
        self.last_drag = (event.x, event.y)

    def wheel(self, event):
        self.zoom = max(0.55, min(1.7, self.zoom + (0.07 if event.delta > 0 else -0.07)))

    def next_action(self):
        if self.queue:
            return self.queue.popleft(), False
        if self.policy_running:
            try:
                # Callback sees only 54 stickers, not info/history.
                action = self.policy(self.env.cube.state) if self.policy else random.randrange(12)
                return ACTIONS[action_index(action)], True
            except Exception as error:
                self.policy_running = False
                self.status.set(f"정책 오류: {error}")
        return None

    def tick(self):
        now = time.perf_counter()
        elapsed = min(now - self.last_tick, 0.1)
        self.last_tick = now
        if not self.paused:
            if self.active is None:
                item = self.next_action()
                if item is not None:
                    move, is_policy = item
                    self.active = [move, is_policy, 0.0, self.duration.get()]
            if self.active:
                self.active[2] += elapsed
                if self.active[2] >= self.active[3]:
                    move, is_policy, _, _ = self.active
                    if is_policy:
                        _, reward, terminated, truncated, info = self.env.step(move)
                        self.detail.set(f"행동: {move} · {info['steps']} / {self.env.max_steps}회\n보상: {reward:+.2f}")
                        if terminated or truncated:
                            self.policy_running = False
                            self.status.set("모델: 완성 성공" if terminated else "시연 종료: 행동 수 제한 도달")
                    else:
                        self.env.cube.move(move)
                        self.detail.set(f"최근 회전: {move}")
                        if not self.queue:
                            self.status.set("완성 상태" if self.env.is_solved() else "회전 완료")
                    self.history.append(move)
                    if self.env.is_solved():
                        self.history.clear()
                    self.active = None
        move = self.active[0] if self.active else None
        progress = min(1.0, self.active[2] / self.active[3]) if self.active else 0.0
        progress = progress * progress * (3 - 2 * progress)
        self.canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        for _, points, color in scene(self.env.cube.state, width, height,
                                       self.yaw, self.pitch, self.zoom, move, progress):
            self.canvas.create_polygon(*[n for point in points for n in point],
                                       fill=color, outline="#101827", width=1)
        title = f"현재 행동: {move}" if move else "마우스로 드래그하여 다른 면도 확인하세요"
        if self.paused:
            title = "일시정지 · " + title
        self.canvas.create_text(24, 28, text=title, fill="#dae3f3", anchor="nw", font=("맑은 고딕", 12))
        self.root.after(16, self.tick)


def main():
    parser = argparse.ArgumentParser(description="3D Rubik's cube viewer")
    parser.add_argument("--policy", help="Python callback module:function, e.g. agent:choose_action")
    args = parser.parse_args()
    policy = None
    if args.policy:
        module, function = args.policy.split(":", 1)
        policy = getattr(importlib.import_module(module), function)
        if not callable(policy):
            parser.error("policy must be callable")
    root = tk.Tk()
    CubeViewer(root, policy)
    root.mainloop()


if __name__ == "__main__":
    main()
