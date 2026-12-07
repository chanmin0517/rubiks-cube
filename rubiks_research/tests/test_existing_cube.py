import unittest
from collections import Counter
from cube_env import ACTIONS, SOLVED, PERMUTATIONS, Cube, CubeEnv, inverse_moves


class CubeTests(unittest.TestCase):
    def test_inverse_every_move(self):
        for move in ACTIONS:
            with self.subTest(move=move):
                cube = Cube()
                cube.scramble(30, seed=8)
                before = cube.state
                cube.apply((move, inverse_moves((move,))[0]))
                self.assertEqual(cube.state, before)

    def test_four_turns(self):
        for move in ACTIONS:
            cube = Cube()
            cube.scramble(20, seed=2)
            before = cube.state
            cube.apply([move] * 4)
            self.assertEqual(cube.state, before)

    def test_scramble_restoration(self):
        for seed in range(100):
            cube = Cube()
            moves = cube.scramble(100, seed=seed)
            self.assertEqual(len(moves), 100)
            self.assertTrue(all(b != inverse_moves((a,))[0]
                                for a, b in zip(moves, moves[1:])))
            self.assertTrue(all(not (a == b == c)
                                for a, b, c in zip(moves, moves[1:], moves[2:])))
            cube.apply(inverse_moves(moves))
            self.assertTrue(cube.is_solved())

    def test_scramble_all_moves_allow_double_but_block_triple_and_inverse(self):
        for action in range(12):
            with self.subTest(action=ACTIONS[action]):
                choices_seen = []
                other = (action + 2) % 12  # A different face.
                requested = iter((action, action, other, action, action))

                class FixedMoves:
                    def choice(self, choices):
                        choices_seen.append(tuple(choices))
                        selected = next(requested)
                        if selected not in choices:
                            raise AssertionError("A double turn or a new run must be allowed")
                        return selected

                cube = Cube()
                moves = cube.scramble(5, rng=FixedMoves())
                self.assertEqual(moves, (ACTIONS[action], ACTIONS[action], ACTIONS[other],
                                         ACTIONS[action], ACTIONS[action]))
                self.assertEqual(choices_seen[0], tuple(range(12)))
                self.assertEqual(tuple(map(len, choices_seen)), (12, 11, 10, 11, 11))
                self.assertIn(action, choices_seen[1])
                self.assertNotIn(action, choices_seen[2])
                self.assertNotIn(action ^ 1, choices_seen[2])
                for previous, choices in zip((action, action, other, action), choices_seen[1:]):
                    self.assertNotIn(previous ^ 1, choices)
                cube.apply(inverse_moves(moves))
                self.assertTrue(cube.is_solved())

    def test_scramble_inverse_allowed_after_an_intervening_move(self):
        requested = iter((6, 0, 7))  # R, U, R': the inverse is not immediate.

        class FixedMoves:
            def choice(self, choices):
                action = next(requested)
                if action not in choices:
                    raise AssertionError("Only an immediate inverse should be forbidden")
                return action

        cube = Cube()
        moves = cube.scramble(3, rng=FixedMoves())
        self.assertEqual(moves, ("R", "U", "R'"))
        cube.apply(inverse_moves(moves))
        self.assertTrue(cube.is_solved())

    def test_permutations_and_face_clockwise(self):
        for face in range(6):
            p = PERMUTATIONS[face * 2]
            self.assertEqual(sorted(p), list(range(54)))
            # Independent 3x3 clockwise matrix mapping, including labeled facelets.
            for row in range(3):
                for col in range(3):
                    self.assertEqual(p[face * 9 + row * 3 + col],
                                     face * 9 + col * 3 + (2 - row))
            self.assertEqual(sum(i != target for i, target in enumerate(p)), 20)

    def test_independent_u_and_f_strip_fixtures(self):
        u = PERMUTATIONS[0]
        for source, target in ((4, 2), (2, 5), (5, 3), (3, 4)):
            for col in range(3):
                self.assertEqual(u[source * 9 + col], target * 9 + col)
        f = PERMUTATIONS[8]
        # U bottom -> R left -> D top (reversed) -> L right -> U bottom.
        strips = ((6, 7, 8), (27, 30, 33), (11, 10, 9), (26, 23, 20))
        for i in range(4):
            for source, target in zip(strips[i], strips[(i + 1) % 4]):
                self.assertEqual(f[source], target)

    def test_centers_and_color_counts(self):
        cube = Cube()
        cube.scramble(1000, seed=9)
        self.assertEqual(Counter(cube.state), Counter(SOLVED))
        self.assertEqual(tuple(cube.state[f * 9 + 4] for f in range(6)), tuple(range(6)))

    def test_opposite_faces_commute(self):
        for a, b in (("U", "D"), ("L", "R"), ("F", "B")):
            cube = Cube()
            cube.apply((a, b, a + "'", b + "'"))
            self.assertTrue(cube.is_solved())

    def test_sexy_move_order_six(self):
        cube = Cube()
        cube.apply(("R", "U", "R'", "U'") * 6)
        self.assertTrue(cube.is_solved())

    def test_observation_immutable(self):
        cube = Cube()
        before = cube.state
        cube.move("R")
        self.assertEqual(before, SOLVED)
        self.assertNotEqual(cube.state, before)

    def test_invalid_inputs(self):
        cube = Cube()
        for action in (-1, 12, True, 0.5, "R2", None):
            with self.assertRaises(ValueError):
                cube.move(action)
        for length in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                cube.scramble(length)
        self.assertEqual(cube.scramble(0), ())


class EnvironmentTests(unittest.TestCase):
    def test_seed(self):
        a, b = CubeEnv(), CubeEnv()
        self.assertEqual(a.reset(seed=123), b.reset(seed=123))
        self.assertEqual(a.reset(), b.reset())

    def test_success_and_episode_guard(self):
        env = CubeEnv(scramble_length=1, max_steps=1)
        with self.assertRaises(RuntimeError):
            env.step(0)
        obs, info = env.reset(seed=8)
        result = env.step(inverse_moves(info["scramble_moves"])[0])
        self.assertEqual(result[:4], (SOLVED, 1.0, True, False))
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_timeout(self):
        env = CubeEnv(scramble_length=0, max_steps=1)
        env.reset()
        _, reward, terminated, truncated, info = env.step("R")
        self.assertEqual((reward, terminated, truncated, info["steps"]), (-0.01, False, True, 1))

    def test_options_and_invalid_action_do_not_consume_step(self):
        env = CubeEnv()
        obs, info = env.reset(options={"scramble_length": 0})
        self.assertEqual(obs, SOLVED)
        self.assertEqual(info["scramble_moves"], ())
        with self.assertRaises(ValueError):
            env.step(99)
        self.assertEqual(env.steps, 0)


class OptionalGymTests(unittest.TestCase):
    def test_checker(self):
        try:
            import gymnasium
        except ImportError:
            self.skipTest("Optional gymnasium is not installed")
        from gymnasium.utils.env_checker import check_env
        from gym_adapter import RubiksCubeEnv
        env = RubiksCubeEnv(render_mode="ansi")
        check_env(env, skip_render_check=True)
        obs, _ = env.reset(seed=42)
        self.assertTrue(env.observation_space.contains(obs))
        env.close()


if __name__ == "__main__":
    unittest.main()
