import os
import sys
sys.path.append(os.path.dirname(__file__))

from sumo_env import SumoEnvironment
from agent import DQNAgent
import numpy as np

def test():
    sumo_cfg = os.path.join(os.path.dirname(__file__), '..', 'sumo', 'intersection.sumocfg')
    env = SumoEnvironment(sumo_cfg)

    state_shape = [(4, 2, 10), (4, 2, 10), (4,)]
    action_size = 4

    agent = DQNAgent(state_shape, action_size)
    agent.load("dqn_model.h5")

    # Test for one episode
    state = env.reset()
    total_reward = 0
    done = False
    steps = 0

    while not done:
        action = agent.act(state, training=False)  # Greedy policy for testing
        next_state, reward, done = env.step(action)
        state = next_state
        total_reward += reward
        steps += 1

    print(f"Test Episode - Total Reward: {total_reward}, Steps: {steps}")
    env.close()

if __name__ == "__main__":
    test()