import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
from collections import deque
import random

class DQNAgent:
    def __init__(self, state_shape, action_size, learning_rate=0.001, gamma=0.95, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995, buffer_size=2000, batch_size=32):
        self.state_shape = state_shape
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.memory = deque(maxlen=buffer_size)
        self.model = self.build_model()
        self.target_model = self.build_model()
        self.update_target_model()

    def build_model(self):
        # Input for position: (4,2,10)
        pos_input = layers.Input(shape=self.state_shape[0])
        pos_flat = layers.Flatten()(pos_input)
        pos_dense = layers.Dense(32, activation='relu')(pos_flat)

        # Input for velocity: (4,2,10)
        vel_input = layers.Input(shape=self.state_shape[1])
        vel_flat = layers.Flatten()(vel_input)
        vel_dense = layers.Dense(32, activation='relu')(vel_flat)

        # Input for signal: (4,)
        sig_input = layers.Input(shape=self.state_shape[2])
        sig_dense = layers.Dense(16, activation='relu')(sig_input)

        # Concatenate
        concat = layers.Concatenate()([pos_dense, vel_dense, sig_dense])
        dense1 = layers.Dense(64, activation='relu')(concat)
        output = layers.Dense(self.action_size, activation='linear')(dense1)

        model = tf.keras.Model(inputs=[pos_input, vel_input, sig_input], outputs=output)
        model.compile(loss='mse', optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate))
        return model

    def update_target_model(self):
        self.target_model.set_weights(self.model.get_weights())

    def act(self, state, training=True):
        if training and np.random.rand() <= self.epsilon:
            return np.random.choice(self.action_size)
        q_values = self.model.predict([np.expand_dims(s, axis=0) for s in state], verbose=0)
        return np.argmax(q_values[0])

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        minibatch = random.sample(self.memory, min(self.batch_size, len(self.memory)))
        for state, action, reward, next_state, done in minibatch:
            target = self.model.predict([np.expand_dims(s, axis=0) for s in state], verbose=0)
            if done:
                target[0][action] = reward
            else:
                t = self.target_model.predict([np.expand_dims(s, axis=0) for s in next_state], verbose=0)
                target[0][action] = reward + self.gamma * np.amax(t[0])
            self.model.fit([np.expand_dims(s, axis=0) for s in state], target, epochs=1, verbose=0)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, name):
        self.model.save_weights(name)

    def load(self, name):
        self.model.load_weights(name)
        self.target_model.load_weights(name)