"""Untrained example callback. Replace with your trained model's inference."""
import random


def choose_action(observation):
    assert len(observation) == 54
    return random.randrange(12)
