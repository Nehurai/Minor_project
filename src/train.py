import os
import sys
sys.path.append(os.path.dirname(__file__))

from mock_env import MockSumoEnvironment
from agent import DQNAgent
import numpy as np

def main():
    # Use mock environment instead of SUMO
    env = MockSumoEnvironment()

    state_shape = [(4, 2, 10), (4, 2, 10), (4,)]
    action_size = 4

    agent = DQNAgent(state_shape, action_size)

    episodes = 20
    batch_size = 32
    target_update_freq = 10

    print("Starting training with mock environment...")
    print(f"Episodes: {episodes}, Batch Size: {batch_size}")
    print("-" * 70)

    for e in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        steps = 0

        while not done:
            action = agent.act(state, training=True)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.replay()
            state = next_state
            total_reward += reward
            steps += 1

        if e % target_update_freq == 0:
            agent.update_target_model()

        if (e + 1) % 10 == 0 or e == 0:
            print(f"Episode {e+1:3d}/{episodes} | Reward: {total_reward:7.2f} | Steps: {steps:4d} | Epsilon: {agent.epsilon:.4f}")

    print("-" * 70)
    print("Training completed!")
    agent.save("dqn_model.h5")
    print("Model saved as dqn_model.h5")

    evaluate_agent(agent, env)
    env.close()


def evaluate_agent(agent, env, episodes=1):
    print("Running trained model for evaluation...")
    agent.epsilon = 0.0
    for i in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        steps = 0

        while not done:
            action = agent.act(state, training=False)
            state, reward, done = env.step(action)
            total_reward += reward
            steps += 1

        print(f"Evaluation Episode {i+1}/{episodes} | Reward: {total_reward:.2f} | Steps: {steps}")
    print("Evaluation complete.")

if __name__ == "__main__":
    main()