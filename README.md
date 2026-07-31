# Traffic Light Optimization Using Reinforcement Learning

This project implements a Deep Q-Learning model to optimize traffic light control at a four-way intersection, reducing vehicle waiting time using SUMO simulation.

## Overview

The system uses Reinforcement Learning where an agent learns to control traffic signals based on real-time traffic conditions. The state includes vehicle positions, velocities, and current signal phase. The agent selects actions to change signal phases and receives rewards based on waiting time reduction.

## Dependencies

- Python 3.x
- TensorFlow
- NumPy
- SUMO (Simulation of Urban Mobility)
- sumolib
- traci

## Installation

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Install SUMO from https://sumo.dlr.de/docs/Installing/index.html

## Usage

### Training the Model

Run the training script to train the DQN agent:

```bash
python src/train.py
```

This will train the agent for 100 episodes and save the trained model as `dqn_model.h5`.

### Testing the Model

After training, test the model's performance:

```bash
python src/test.py
```

## Project Structure

- `src/agent.py`: DQN Agent implementation with replay buffer
- `src/sumo_env.py`: SUMO environment wrapper
- `src/train.py`: Training script
- `src/test.py`: Testing script
- `sumo/`: SUMO configuration files
  - `intersection.sumocfg`: Main configuration
  - `net.xml`: Network definition
  - `routes.xml`: Traffic routes

## Model Architecture

The neural network consists of:
- Convolutional layers for processing position and velocity matrices
- Dense layers for signal state processing
- Concatenation and fully connected layers for Q-value prediction

## Features

- Experience replay buffer for stable learning
- Target network for Q-learning stability
- Epsilon-greedy exploration strategy
- Model saving/loading capabilities

- Python 3.x
- SUMO (Simulation of Urban Mobility) - Download from https://sumo.dlr.de/docs/Downloads.php
- Libraries listed in requirements.txt

## Installation

1. Install SUMO and add to PATH.
2. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

Run the main script:
```
python src/main.py
```

## Project Structure

- `src/`: Source code
- `requirements.txt`: Python dependencies
- `README.md`: This file

## Model Details

- **State**: Position matrix (P), Velocity matrix (V), Traffic signal state (L)
- **Actions**: Choose green signal for North, South, East, or West
- **Reward**: Negative of change in total waiting time
- **Algorithm**: Deep Q-Learning with neural network approximation

## Simulation

Uses SUMO with TraCI interface for realistic traffic simulation.

## Future Work

- Multi-intersection control
- Real-time sensor integration
- Advanced RL algorithms