"""Exact 54-facelet cube and dependency-free RL environment (Python 3.10+)."""
from __future__ import annotations

import operator
import random

FACES = ("U", "D", "L", "R", "F", "B")
ACTIONS = tuple(move for face in FACES for move in (face, face + "'"))
SOLVED = tuple(color for color in range(6) for _ in range(9))

# x = right, y = up, z = front. Each face is viewed from outside.
# (normal, screen-right, screen-up); rows run top to bottom.
FRAMES = (
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def clockwise(v, axis):
    """Rotate -90 degrees about outward axis: clockwise viewed from outside."""
    x, y, z = axis
    a, b, c = v
    cross = (y * c - z * b, z * a - x * c, x * b - y * a)
    parallel = dot(axis, v)
    return tuple(axis[i] * parallel - cross[i] for i in range(3))


def build_permutations():
    stickers = []
    for normal, right, up in FRAMES:
        for row in range(3):
            for col in range(3):
                position = tuple(normal[i] + (col - 1) * right[i]
                                 + (1 - row) * up[i] for i in range(3))
                stickers.append((position, normal))
    lookup = {sticker: i for i, sticker in enumerate(stickers)}
    permutations = []
    for axis, _, _ in FRAMES:
        destinations = []
        for position, normal in stickers:
            target = (clockwise(position, axis), clockwise(normal, axis)) \
                if dot(position, axis) == 1 else (position, normal)
            destinations.append(lookup[target])
        inverse = [0] * 54
        for source, target in enumerate(destinations):
            inverse[target] = source
        permutations.extend((tuple(destinations), tuple(inverse)))
    return tuple(permutations)


PERMUTATIONS = build_permutations()  # source index -> destination index


def action_index(action):
    if isinstance(action, str):
        try:
            return ACTIONS.index(action)
        except ValueError:
            raise ValueError(f"Unknown move {action!r}; use {ACTIONS}") from None
    if isinstance(action, bool):
        raise ValueError("Action must be an integer 0..11 or a move name")
    try:
        index = operator.index(action)
    except TypeError:
        raise ValueError("Action must be an integer 0..11 or a move name") from None
    if not 0 <= index < 12:
        raise ValueError("Action must be in 0..11")
    return index


def inverse_moves(moves):
    """Undo a sequence by reversing order and inverting every move."""
    return tuple(ACTIONS[action_index(move) ^ 1] for move in reversed(tuple(moves)))


def nonnegative_int(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative integer")
    try:
        result = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be a nonnegative integer") from None
    if result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


class Cube:
    """Only legal turns modify state; no arbitrary (possibly illegal) state setter."""

    def __init__(self):
        self.reset()

    @property
    def state(self):
        return tuple(self._state)

    def reset(self):
        self._state = list(SOLVED)
        return self.state

    def move(self, action):
        permutation = PERMUTATIONS[action_index(action)]
        next_state = [0] * 54
        for source, target in enumerate(permutation):
            next_state[target] = self._state[source]
        self._state = next_state
        return self.state

    def apply(self, moves):
        for move in moves:
            self.move(move)
        return self.state

    def is_solved(self):
        return self.state == SOLVED

    def scramble(self, length=10, *, seed=None, rng=None):
        """Apply a random walk to CURRENT state; return its move sequence.

        Exclude the preceding move's inverse and a third identical move in a
        row. Two identical moves are allowed. These rules start fresh per call.
        Length is not optimal solution distance; states are not sampled uniformly.
        """
        length = nonnegative_int(length, "length")
        if seed is not None and rng is not None:
            raise ValueError("Use either seed or rng")
        rng = rng if rng is not None else random.Random(seed)
        moves = []
        previous_action = None
        repeat_count = 0
        for _ in range(length):
            forbidden = None if previous_action is None else previous_action ^ 1
            choices = [i for i in range(12) if i != forbidden
                       and not (repeat_count >= 2 and i == previous_action)]
            action = rng.choice(choices)
            self.move(action)
            moves.append(ACTIONS[action])
            repeat_count = repeat_count + 1 if action == previous_action else 1
            previous_action = action
        return tuple(moves)

    def render(self):
        rows = [[" ".join(FACES[c] for c in self._state[f * 9 + r * 3:f * 9 + r * 3 + 3])
                 for r in range(3)] for f in range(6)]
        net = ["      " + row for row in rows[0]]
        net += ["  ".join(rows[f][r] for f in (2, 4, 3, 5)) for r in range(3)]
        net += ["      " + row for row in rows[1]]
        return "\n".join(net)


class CubeEnv:
    """Gymnasium-style API using immutable tuples, without third-party packages.

    Reward: +1 on solving, -0.01 otherwise. Success takes priority over timeout.
    Call reset before step and after either episode-ending flag.
    """

    def __init__(self, scramble_length=3, max_steps=100):
        self.scramble_length = nonnegative_int(scramble_length, "scramble_length")
        self.max_steps = nonnegative_int(max_steps, "max_steps")
        if self.max_steps == 0:
            raise ValueError("max_steps must be positive")
        self.cube = Cube()
        self._rng = random.Random()
        self._ended = True
        self.steps = 0

    def _info(self):
        return {"is_solved": self.cube.is_solved(), "steps": self.steps,
                "matched_stickers": sum(a == b for a, b in zip(self.cube.state, SOLVED))}

    def reset(self, *, seed=None, options=None):
        length = nonnegative_int((options or {}).get("scramble_length", self.scramble_length),
                                 "scramble_length")
        if seed is not None:
            self._rng.seed(seed)
        self.cube.reset()
        moves = self.cube.scramble(length, rng=self._rng)
        self.steps = 0
        self._ended = False
        info = self._info()
        info["scramble_moves"] = moves  # debugging only, never a policy input
        return self.cube.state, info

    def step(self, action):
        if self._ended:
            raise RuntimeError("Call reset before step or after episode end")
        self.cube.move(action)
        self.steps += 1
        terminated = self.cube.is_solved()
        truncated = self.steps >= self.max_steps and not terminated
        self._ended = terminated or truncated
        return self.cube.state, (1.0 if terminated else -0.01), terminated, truncated, self._info()

    def is_solved(self):
        return self.cube.is_solved()

    def render(self):
        return self.cube.render()

