import math
import unittest
import time
from collections import deque
from unittest.mock import patch
from cube_env import ACTIONS, FRAMES, PERMUTATIONS, Cube, dot
from view3d import FACELETS, COLORS, polygons, rotate, scene


class Variable:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class DummyWidget:
    def __getattr__(self, name):
        return lambda *args, **kwargs: 500


class ControllerTests(unittest.TestCase):
    def viewer(self):
        from viewer_3d import CubeViewer
        from cube_env import CubeEnv
        viewer = CubeViewer.__new__(CubeViewer)
        viewer.root = viewer.canvas = DummyWidget()
        viewer.env = CubeEnv(max_steps=1)
        viewer.env.reset(options={"scramble_length": 0})
        viewer.queue = deque()
        viewer.history = []
        viewer.active = None
        viewer.policy_running = viewer.paused = False
        viewer.policy = None
        viewer.yaw, viewer.pitch, viewer.zoom = .55, -.42, 1
        viewer.duration = Variable(.001)
        viewer.status, viewer.detail, viewer.length = Variable(""), Variable(""), Variable("1")
        return viewer

    def tick(self, viewer):
        viewer.last_tick = time.perf_counter() - 1
        with patch("viewer_3d.scene", return_value=[]):
            viewer.tick()

    def test_manual_move_and_restore(self):
        viewer = self.viewer()
        viewer.manual("R")
        self.tick(viewer)
        self.assertFalse(viewer.env.is_solved())
        viewer.restore()
        self.tick(viewer)
        self.assertTrue(viewer.env.is_solved())
        self.assertEqual(viewer.history, [])

    def test_policy_receives_state_and_terminates(self):
        from cube_env import action_index
        viewer = self.viewer()
        viewer.start_policy()
        before = viewer.env.cube.state
        undo = action_index(viewer.history[0]) ^ 1
        observed = []
        viewer.policy = lambda state: observed.append(state) or undo
        self.tick(viewer)
        self.assertEqual(observed, [before])
        self.assertEqual(viewer.env.steps, 1)
        self.assertTrue(viewer.env.is_solved())
        self.assertFalse(viewer.policy_running)

    def test_pause_and_stop_finish_inflight_move(self):
        viewer = self.viewer()
        viewer.active = ["R", False, 0, .001]
        viewer.queue.append("U")
        viewer.paused = True
        self.tick(viewer)
        self.assertTrue(viewer.env.is_solved())
        viewer.stop()
        self.tick(viewer)
        self.assertEqual(viewer.history, ["R"])
        self.assertFalse(viewer.queue)

    def test_invalid_policy_is_stopped(self):
        viewer = self.viewer()
        viewer.policy_running = True
        viewer.policy = lambda state: 99
        self.tick(viewer)
        self.assertFalse(viewer.policy_running)
        self.assertEqual(viewer.env.steps, 0)


class GeometryTests(unittest.TestCase):
    def test_animation_endpoint_matches_all_logical_moves(self):
        cube = Cube()
        cube.scramble(40, seed=42)
        for action, move in enumerate(ACTIONS):
            axis = FRAMES[action // 2][0]
            angle = (-1 if action % 2 == 0 else 1) * math.pi / 2
            for source, (position, normal, _, _) in enumerate(FACELETS):
                if dot(position, axis) == 1:
                    position = tuple(round(x) for x in rotate(position, axis, angle))
                    normal = tuple(round(x) for x in rotate(normal, axis, angle))
                target = PERMUTATIONS[action][source]
                self.assertEqual((position, normal), FACELETS[target][:2])
            animated = polygons(cube.state, move, 1.0)[156:]
            # Compare actual sticker corner sets at the endpoint against permuted colors.
            next_state = [0] * 54
            for source, target in enumerate(PERMUTATIONS[action]):
                next_state[target] = cube.state[source]
            expected = polygons(next_state)[156:]
            key = lambda poly: (tuple(sorted(tuple(round(n, 6) for n in v) for v in poly[0])), poly[2])
            self.assertEqual(sorted(map(key, animated)), sorted(map(key, expected)))

    def test_geometry_count_and_projection(self):
        self.assertEqual(len(polygons(Cube().state)), 26 * 6 + 54)
        for progress in (0, .25, .5, .75, 1):
            projected = scene(Cube().state, 800, 700, action="R", progress=progress)
            self.assertTrue(projected)
            for _, points, _ in projected:
                self.assertTrue(all(math.isfinite(v) for point in points for v in point))


if __name__ == "__main__":
    unittest.main()
