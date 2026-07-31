import numpy as np

class MockSumoEnvironment:
    """Mock SUMO environment for testing without SUMO simulation"""
    def __init__(self, sumo_cfg=None, num_cells=10, max_steps=100):
        self.num_cells = num_cells
        self.max_steps = max_steps
        self.step_count = 0
        self.previous_waiting_time = 0

    def reset(self):
        self.step_count = 0
        self.previous_waiting_time = 0
        return self.get_state()

    def get_state(self):
        # Position matrix: 4 directions x 2 lanes x num_cells
        position = np.random.rand(4, 2, self.num_cells).astype(np.float32)
        position[position < 0.7] = 0  # Sparse representation
        
        velocity = np.random.rand(4, 2, self.num_cells).astype(np.float32)
        velocity[velocity < 0.7] = 0
        
        # Traffic signal state: one-hot
        signal = np.zeros(4, dtype=np.float32)
        signal[self.step_count % 4] = 1
        
        return position, velocity, signal

    def step(self, action):
        self.step_count += 1
        
        state = self.get_state()
        
        # Simulate reward: positive if action reduces congestion
        congestion = np.sum(state[0]) + np.sum(state[1])
        reward = max(0, 10 - congestion)
        
        done = self.step_count >= self.max_steps
        
        return state, reward, done

    def close(self):
        pass