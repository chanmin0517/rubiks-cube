from cube_env import ACTIONS, SOLVED, PERMUTATIONS, Cube, CubeEnv, action_index


def transition(state, action):
    result = [0] * 54
    for source, target in enumerate(PERMUTATIONS[action_index(action)]):
        result[target] = state[source]
    return tuple(result)


def valid_scramble(moves):
    actions = [action_index(a) for a in moves]
    return (all(b != (a ^ 1) for a, b in zip(actions, actions[1:]))
            and all(not (a == b == c) for a, b, c in zip(actions, actions[1:], actions[2:])))


class ResearchEnv(CubeEnv):
    def __init__(self, cfg):
        super().__init__(max_steps=cfg["max_episode_steps"])
        self.success_reward = cfg["success_reward"]
        self.step_reward = cfg["step_reward"]

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        reward = self.success_reward if terminated else self.step_reward
        return obs, reward, terminated, truncated, info


def new_episode(env, depth, seed_rng, attempts=1000):
    """Depth is selected once; reject solved starts without changing its weight."""
    for rejected in range(attempts):
        seed = seed_rng.randrange(2**63)
        obs, _ = env.reset(seed=seed, options={"scramble_length": depth})
        if not env.is_solved():
            return obs, {"depth": depth, "scramble_seed": seed, "actions": []}, rejected
    raise RuntimeError("Too many solved starts; check environment and reset_attempt_limit")
