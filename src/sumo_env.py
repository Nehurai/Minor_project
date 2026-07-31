import traci
import numpy as np
import os
import sys

class SumoEnvironment:
    def __init__(self, sumo_cfg, num_cells=10, max_steps=1000):
        self.sumo_cfg = sumo_cfg
        self.num_cells = num_cells
        self.max_steps = max_steps
        self.directions = ['north_in', 'south_in', 'east_in', 'west_in']
        self.signal_phases = [0, 1, 2, 3]  # 0: north-south, 1: east-west, etc. Assume phases correspond
        self.cell_length = 5.0  # meters per cell
        self.reset()

    def reset(self):
        if traci.isLoaded():
            traci.close()
        traci.start(["sumo", "-c", self.sumo_cfg, "--no-step-log", "true"])
        self.step_count = 0
        self.previous_waiting_time = 0
        return self.get_state()

    def get_state(self):
        # Position matrix: 4 directions x 2 lanes x num_cells
        position = np.zeros((4, 2, self.num_cells))
        velocity = np.zeros((4, 2, self.num_cells))

        for d, edge in enumerate(self.directions):
            lane_ids = [f"{edge}_{i}" for i in range(2)]
            for l, lane_id in enumerate(lane_ids):
                vehicles = traci.lane.getLastStepVehicleIDs(lane_id)
                for veh in vehicles:
                    pos = traci.vehicle.getLanePosition(veh)
                    speed = traci.vehicle.getSpeed(veh)
                    cell = min(int(pos / self.cell_length), self.num_cells - 1)
                    position[d, l, cell] = 1
                    velocity[d, l, cell] = speed / traci.vehicle.getMaxSpeed(veh)  # normalized

        # Traffic signal state: one-hot
        current_phase = traci.trafficlight.getPhase("center")
        signal = np.zeros(4)
        signal[current_phase % 4] = 1  # assume phases 0,2 for NS, 1,3 for EW

        return position, velocity, signal

    def step(self, action):
        # Set signal phase
        phase = action * 2  # 0 for NS, 2 for EW, etc.
        traci.trafficlight.setPhase("center", phase)
        traci.simulationStep()

        # Get new state
        state = self.get_state()

        # Calculate reward
        current_waiting_time = sum(traci.vehicle.getWaitingTime(veh) for veh in traci.vehicle.getIDList())
        reward = self.previous_waiting_time - current_waiting_time
        self.previous_waiting_time = current_waiting_time

        # Check done
        self.step_count += 1
        done = self.step_count >= self.max_steps or traci.simulation.getMinExpectedNumber() == 0

        return state, reward, done

    def close(self):
        traci.close()