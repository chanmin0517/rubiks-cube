from cube_env import CubeEnv, inverse_moves


def main():
    env = CubeEnv(scramble_length=5)
    observation, info = env.reset(seed=42)
    print("Scramble:", " ".join(info["scramble_moves"]))
    print(env.render())
    print("\nUndo (verification demo, not a learned policy):")
    for move in inverse_moves(info["scramble_moves"]):
        observation, reward, terminated, truncated, info = env.step(move)
        print(f"{move:2} reward={reward:5.2f} solved={terminated}")
        if terminated or truncated:
            break
    print(env.render())
    assert env.is_solved()


if __name__ == "__main__":
    main()
