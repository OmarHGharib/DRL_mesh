import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
import os

# Create log dir for tracking learning
log_dir = "/tmp/gym/"
os.makedirs(log_dir, exist_ok=True)

class DenseGridEnv(gym.Env):
    """
    A High-Density Grid Environment with Pre-Assigned Targets.
    Logic: Agents are pilots. They are given a ticket (target coordinates)
           and must fly there immediately.
    """
    def __init__(self, grid_size=5, max_steps=100):
        super(DenseGridEnv, self).__init__()
        self.grid_size = float(grid_size)
        self.max_steps = max_steps
        self.num_agents = int((grid_size - 1) ** 2)

        # Actions: 0:Stay, 1:Up, 2:Down, 3:Left, 4:Right
        self.action_space = spaces.Discrete(5)

        # Observation Space:
        # 0-1. Vector to ASSIGNED Target (dx, dy)
        # 2-3. Vector to nearest Neighbor
        # 4.   Distance to nearest Neighbor
        # 5-6. Wall distances
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(7,), dtype=np.float32)

        self.agents = None
        self.assigned_targets = None
        self.current_step = 0
        self.agent_idx = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # 1. Initialize Agents Randomly
        self.agents = np.random.uniform(0.5, self.grid_size - 0.5, size=(self.num_agents, 2)).astype(np.float32)

        # 2. Generate all Valid Targets (Internal Intersections)
        targets = []
        for x in range(1, int(self.grid_size)):
            for y in range(1, int(self.grid_size)):
                targets.append([float(x), float(y)])
        targets = np.array(targets)

        # 3. ASSIGNMENT PHASE (Greedy matching)
        self.assigned_targets = np.zeros_like(self.agents)
        available_indices = list(range(len(targets)))

        for i in range(self.num_agents):
            me = self.agents[i]
            # Find closest available target
            dists = np.linalg.norm(targets[available_indices] - me, axis=1)
            best_local_idx = np.argmin(dists)
            best_global_idx = available_indices[best_local_idx]

            self.assigned_targets[i] = targets[best_global_idx]
            del available_indices[best_local_idx]

        self.current_step = 0
        self.agent_idx = 0
        return self._get_obs(0), {}

    def _get_obs(self, agent_id):
        me = self.agents[agent_id]
        target = self.assigned_targets[agent_id]

        # 1. GOAL VECTOR (Critical)
        grid_dx = target[0] - me[0]
        grid_dy = target[1] - me[1]

        # 2. NEIGHBOR AWARENESS
        others = np.delete(self.agents, agent_id, axis=0)
        if len(others) > 0:
            dists = np.linalg.norm(others - me, axis=1)
            nearest_n_idx = np.argmin(dists)
            n_dist = dists[nearest_n_idx]
            n_vec = others[nearest_n_idx] - me
        else:
            n_dist = 5.0
            n_vec = np.zeros(2)

        # 3. WALL AWARENESS
        wall_x = min(me[0], self.grid_size - me[0])
        wall_y = min(me[1], self.grid_size - me[1])

        obs = np.array([
            grid_dx,
            grid_dy,
            np.clip(n_vec[0], -2, 2),
            np.clip(n_vec[1], -2, 2),
            np.clip(n_dist, 0, 3),
            wall_x / self.grid_size,
            wall_y / self.grid_size
        ], dtype=np.float32)
        return obs

    def step(self, action):
        i = self.agent_idx
        me = self.agents[i]
        target = self.assigned_targets[i]

        prev_dist = np.linalg.norm(me - target)

        # Move
        step_size = 0.1
        if action == 1: me[1] += step_size
        elif action == 2: me[1] -= step_size
        elif action == 3: me[0] -= step_size
        elif action == 4: me[0] += step_size

        # Clip to board
        me = np.clip(me, 0.1, self.grid_size - 0.1)
        self.agents[i] = me

        # --- REWARD ENGINEERING ---
        curr_dist = np.linalg.norm(me - target)

        # 1. SHAPING REWARD: Reward moving closer
        reward = (prev_dist - curr_dist) * 10.0

        # 2. POSITION PENALTY
        if curr_dist > 0.15:
            reward -= 0.05

        # 3. ARRIVAL BONUS
        if curr_dist < 0.15:
            reward += 1.0

        # 4. COLLISION PENALTY
        others = np.delete(self.agents, i, axis=0)
        if len(others) > 0:
            dists = np.linalg.norm(others - me, axis=1)
            min_dist = np.min(dists)
            if min_dist < 0.3:
                reward -= 1.0

        # Turn management
        self.agent_idx += 1
        truncated = False
        terminated = False

        if self.agent_idx >= self.num_agents:
            self.agent_idx = 0
            self.current_step += 1
            if self.current_step >= self.max_steps:
                truncated = True

        return self._get_obs(self.agent_idx), reward, terminated, truncated, {}

# ==========================================
# 1. TRAINING
# ==========================================

print("--- Training on 5x5 Grid ---")
# Wrap env in Monitor to track stats for graphing
train_env = Monitor(DenseGridEnv(grid_size=5, max_steps=100), log_dir)

model = DQN(
    "MlpPolicy",
    train_env,
    verbose=0,
    learning_rate=1e-3,
    buffer_size=50000,
    batch_size=64,
    gamma=0.95,
    exploration_fraction=0.3,
)

# Train
model.learn(total_timesteps=120000, progress_bar=True)
print("--- Training Complete ---")

# ==========================================
# 2. PLOT LEARNING CURVE
# ==========================================
def plot_learning_curve(log_folder, title='Learning Curve'):
    x, y = ts2xy(load_results(log_folder), 'timesteps')

    # Calculate moving average for smoother graph
    window = 50
    if len(y) > window:
        y_smooth = np.convolve(y, np.ones(window)/window, mode='valid')
        x_smooth = x[len(x) - len(y_smooth):]
    else:
        y_smooth, x_smooth = y, x

    plt.figure(figsize=(10, 5))
    plt.plot(x, y, alpha=0.3, color='gray', label='Raw Reward')
    plt.plot(x_smooth, y_smooth, color='blue', linewidth=2, label='Moving Average')
    plt.title(title)
    plt.xlabel('Timesteps')
    plt.ylabel('Episode Reward')
    plt.legend()
    plt.grid(True)
    plt.show()

plot_learning_curve(log_dir)

# ==========================================
# 3. BEFORE & AFTER VISUALIZATION
# ==========================================

def run_visual_test(n_size, title):
    print(f"\n--- {title} (Grid: {n_size}x{n_size}) ---")
    env = DenseGridEnv(grid_size=n_size)
    env.reset()

    start_pos = env.agents.copy()
    targets = env.assigned_targets.copy()

    # --- PLOT 1: BEFORE (Start State) ---
    fig1, ax1 = plt.subplots(figsize=(6, 6))
    s = float(n_size)
    ax1.set_xlim(0, s); ax1.set_ylim(0, s)
    ax1.set_xticks(np.arange(0, s+1)); ax1.set_yticks(np.arange(0, s+1))
    ax1.grid(True, linestyle='-', alpha=0.3)

    # Draw Targets (Empty slots)
    ax1.scatter(targets[:,0], targets[:,1], c='green', marker='x', s=50, label='Targets')
    # Draw Agents (Start positions)
    ax1.scatter(start_pos[:,0], start_pos[:,1], c='red', s=80, edgecolors='black', label='Agents (Start)')

    # Draw dashed lines showing where they SHOULD go
    for i in range(len(start_pos)):
         ax1.plot([start_pos[i,0], targets[i,0]], [start_pos[i,1], targets[i,1]], 'k:', alpha=0.3)

    ax1.set_title(f"BEFORE: {title}\n(Red = Agents, Green = Targets)")
    ax1.legend(loc='upper right')
    plt.show()

    # --- SIMULATION ---
    sim_steps = n_size * 25
    print("Simulating movement...")
    for _ in range(sim_steps):
        for i in range(env.num_agents):
            obs = env._get_obs(i)
            action, _ = model.predict(obs, deterministic=True)

            me = env.agents[i]
            step = 0.1
            if action == 1: me[1] += step
            elif action == 2: me[1] -= step
            elif action == 3: me[0] -= step
            elif action == 4: me[0] += step
            env.agents[i] = np.clip(me, 0.1, n_size - 0.1)

    # --- PLOT 2: AFTER (End State) ---
    final_pos = env.agents
    dists_to_target = np.linalg.norm(final_pos - targets, axis=1)
    success_count = np.sum(dists_to_target < 0.2)

    fig2, ax2 = plt.subplots(figsize=(6, 6))
    ax2.set_xlim(0, s); ax2.set_ylim(0, s)
    ax2.set_xticks(np.arange(0, s+1)); ax2.set_yticks(np.arange(0, s+1))
    ax2.grid(True, linestyle='-', alpha=0.3)

    # Draw Connections: Final Pos -> Target
    for i in range(len(final_pos)):
        # Green line if close, Red line if far
        color = 'green' if dists_to_target[i] < 0.2 else 'red'
        width = 2 if dists_to_target[i] < 0.2 else 1

        # Line from Agent to Target
        ax2.plot([final_pos[i,0], targets[i,0]], [final_pos[i,1], targets[i,1]], color=color, linestyle='-', linewidth=width, alpha=0.6)

        # Draw Target
        ax2.scatter(targets[i,0], targets[i,1], c='black', marker='x', s=30, alpha=0.5)

    # Draw Agents
    ax2.scatter(final_pos[:,0], final_pos[:,1], c='blue', s=80, edgecolors='white', zorder=3, label='Agents (End)')

    ax2.set_title(f"AFTER: {title}\nSuccess: {success_count}/{env.num_agents}")
    plt.show()

# Run Viz
run_visual_test(5, "5x5 Grid Test")
run_visual_test(7, "7x7 Grid Test")