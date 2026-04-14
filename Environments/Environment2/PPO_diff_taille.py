# @title Run Grid World Training
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
from IPython import display
import random

# ==========================================
# 1. CONFIGURATION (Random N)
# ==========================================
# Randomly choose n between 3 and 6
current_n = random.randint(3, 6)
num_agents = (current_n - 1) ** 2

# Dynamic Training Steps based on complexity
# n=3 (4 agents) -> ~100k steps
# n=6 (25 agents) -> ~400k steps
training_steps = 1000000 + (num_agents * 20000)

print(f"--- CONFIGURATION ---")
print(f"Grid Size (n): {current_n}x{current_n}")
print(f"Agents to Train: {num_agents}")
print(f"Training Steps: {training_steps}")
print(f"---------------------")

# ==========================================
# 2. THE ENVIRONMENT
# ==========================================
class GeneralGridEnv(gym.Env):
    def __init__(self, n):
        super(GeneralGridEnv, self).__init__()

        self.n = n
        self.square_size = float(n)

        # Grid Lines: 1, 2, ..., n-1
        self.lines = np.arange(1, n, dtype=np.float32)
        self.num_agents = (n - 1) ** 2

        # Action: Velocity (dx, dy)
        self.action_space = spaces.Box(
            low=-0.1, high=0.1,
            shape=(self.num_agents * 2,),
            dtype=np.float32
        )

        # Observation: Position (x, y)
        self.observation_space = spaces.Box(
            low=0, high=self.square_size,
            shape=(self.num_agents * 2,),
            dtype=np.float32
        )

        self.state = None
        self.max_steps = 150
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Random start positions, slightly padded from walls
        self.state = self.np_random.uniform(
            low=0.2, high=self.square_size - 0.2,
            size=(self.num_agents, 2)
        ).astype(np.float32)
        self.current_step = 0
        return self.state.flatten(), {}

    def step(self, action):
        self.current_step += 1

        # Update Positions
        movements = action.reshape(self.num_agents, 2)
        self.state += movements
        self.state = np.clip(self.state, 0, self.square_size)

        reward = 0

        # 1. Wall Penalty (Stay inside 0.1 to n-0.1)
        # We penalize if they touch the outer boundary
        mask_x = (self.state[:, 0] < 0.1) | (self.state[:, 0] > self.square_size - 0.1)
        mask_y = (self.state[:, 1] < 0.1) | (self.state[:, 1] > self.square_size - 0.1)

        # If any agent is out of bounds, penalize
        reward -= np.sum(mask_x | mask_y) * 5.0

        # 2. Line Attraction
        # Calculate distance to nearest grid line for X and Y
        # We use broadcasting to check distance to all lines at once
        x_dists = np.abs(self.state[:, 0:1] - self.lines)
        y_dists = np.abs(self.state[:, 1:2] - self.lines)

        min_x_dist = np.min(x_dists, axis=1)
        min_y_dist = np.min(y_dists, axis=1)

        # Penalize distance from grid lines
        reward -= np.sum(min_x_dist + min_y_dist)

        # 3. Collision Penalty (Simple separation logic)
        # For efficiency with many agents, we do a quick check
        # Instead of full N*N matrix, we just check if agents are too close
        # This is a simplified "Repulsion" force
        for i in range(self.num_agents):
             # Check against other agents
             # (Only checking a few neighbors or full loop depending on N size)
             # Full loop is fine for N=6 (25 agents)
             diffs = self.state - self.state[i]
             dists = np.linalg.norm(diffs, axis=1)
             # Count how many are too close (< 0.4) excluding itself (dist=0)
             collisions = np.sum((dists < 0.4) & (dists > 0))
             reward -= collisions * 1.0

        # 4. Success Check
        # An agent is "done" if it is close (<0.1) to an intersection
        agents_done_mask = (min_x_dist < 0.1) & (min_y_dist < 0.1)
        num_done = np.sum(agents_done_mask)

        reward += num_done * 2.0

        terminated = (num_done == self.num_agents)
        truncated = self.current_step >= self.max_steps

        return self.state.flatten(), reward, terminated, truncated, {}

# ==========================================
# 3. TRAINING
# ==========================================

env = GeneralGridEnv(n=current_n)
model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003, ent_coef=0.01)

print("Starting Training...")
model.learn(total_timesteps=training_steps)
print("Training Finished.")

# ==========================================
# 4. COLAB VISUALIZATION
# ==========================================

def visualize_colab(model, env):
    obs, _ = env.reset()
    points = obs.reshape(env.num_agents, 2)

    # Create figure
    fig, ax = plt.subplots(figsize=(6,6))

    print("Generating Animation...")

    for step in range(100):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, _ = env.step(action)
        points = obs.reshape(env.num_agents, 2)

        ax.clear()

        # Draw Limits
        s = env.square_size
        ax.set_xlim(0, s)
        ax.set_ylim(0, s)
        ax.set_xticks(np.arange(0, s+1))
        ax.set_yticks(np.arange(0, s+1))
        ax.grid(True, linestyle='--', alpha=0.3)

        # Draw Grid Lines
        for l in env.lines:
            ax.axvline(l, color='red', alpha=0.3)
            ax.axhline(l, color='red', alpha=0.3)

        # Draw Agents
        ax.scatter(points[:, 0], points[:, 1], c='blue', s=80, zorder=3)

        ax.set_title(f"Size {env.n}x{env.n} ({env.num_agents} Agents) | Step: {step}")

        # Render in Colab
        display.display(plt.gcf())
        display.clear_output(wait=True)

        if done:
            print(f"Success! All {env.num_agents} agents reached intersections.")
            break

    plt.close()

# Run the visualization
visualize_colab(model, env)