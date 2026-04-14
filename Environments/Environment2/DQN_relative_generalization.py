import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from gymnasium import spaces
from stable_baselines3 import DQN

class DenseGridEnv(gym.Env):
    """
    A High-Density Grid Environment.
    Key Feature: 'Repulsion Field' logic to force agents apart in crowded grids.
    """
    def __init__(self, grid_size=5, max_steps=150):
        super(DenseGridEnv, self).__init__()
        self.grid_size = float(grid_size)
        self.max_steps = max_steps

        # 5x5 Grid -> 16 Agents (Internal intersections)
        # 7x7 Grid -> 36 Agents
        self.num_agents = int((grid_size - 1) ** 2)

        # Actions: 0:Stay, 1:Up, 2:Down, 3:Left, 4:Right
        self.action_space = spaces.Discrete(5)

        # Observation Space (Relative inputs for generalization):
        # 1-2. Vector to nearest integer (dx, dy)
        # 3-4. Vector to nearest Neighbor (nx, ny)
        # 5.   Distance to nearest Neighbor
        # 6-7. Normalized distance to walls (wx, wy)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(7,), dtype=np.float32)

        self.agents = None
        self.current_step = 0
        self.agent_idx = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Initialize agents randomly but slightly centered to force them to learn spreading
        self.agents = np.random.uniform(0.5, self.grid_size - 0.5, size=(self.num_agents, 2)).astype(np.float32)
        self.current_step = 0
        self.agent_idx = 0
        return self._get_obs(0), {}

    def _get_obs(self, agent_id):
        me = self.agents[agent_id]

        # 1. Grid Alignment (The "Goal")
        grid_dx = me[0] - round(me[0])
        grid_dy = me[1] - round(me[1])

        # 2. Nearest Neighbor (The "Constraint")
        others = np.delete(self.agents, agent_id, axis=0)
        if len(others) > 0:
            dists = np.linalg.norm(others - me, axis=1)
            nearest_idx = np.argmin(dists)
            n_dist = dists[nearest_idx]
            n_vec = others[nearest_idx] - me
        else:
            n_dist = 5.0
            n_vec = np.zeros(2)

        # 3. Wall Awareness (Critical for 7x7 to avoid edge sticking)
        wall_x = min(me[0], self.grid_size - me[0])
        wall_y = min(me[1], self.grid_size - me[1])

        obs = np.array([
            grid_dx,
            grid_dy,
            np.clip(n_vec[0], -2, 2), # Clip neighbor view to local area
            np.clip(n_vec[1], -2, 2),
            np.clip(n_dist, 0, 3),
            wall_x / self.grid_size,  # Normalize wall dist
            wall_y / self.grid_size
        ], dtype=np.float32)
        return obs

    def step(self, action):
        i = self.agent_idx
        me = self.agents[i]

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
        reward = -0.01 # Time penalty

        # 1. Alignment (Go to integer)
        dist_grid = np.linalg.norm([me[0] - round(me[0]), me[1] - round(me[1])])
        reward -= dist_grid * 1.5

        if dist_grid < 0.1:
            reward += 2.0 # Higher bonus for locking in

        # 2. Crowd Repulsion (The most important part for 7x7)
        # If too close to ANY neighbor, get penalized.
        others = np.delete(self.agents, i, axis=0)
        if len(others) > 0:
            dists = np.linalg.norm(others - me, axis=1)
            min_dist = np.min(dists)

            # Heavy penalty if entering another agent's "personal bubble" (radius 0.5)
            if min_dist < 0.5:
                reward -= (0.5 - min_dist) * 20.0

            # Crash penalty
            if min_dist < 0.15:
                reward -= 10.0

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
# 1. TRAINING (5x5 Grid -> 16 Agents)
# ==========================================

print("--- Training on 5x5 Grid (16 Agents) ---")
# Increased complexity requires longer training
train_env = DenseGridEnv(grid_size=5, max_steps=150)

model = DQN(
    "MlpPolicy",
    train_env,
    verbose=0,
    learning_rate=3e-4,        # Slower, more precise learning
    buffer_size=100000,        # Large buffer for diverse experiences
    batch_size=128,            # Stable updates
    gamma=0.99,                # Long-term planning
    exploration_fraction=0.5,  # Explore 50% of the time
    target_update_interval=1000
)

# Train for 120k steps to ensure convergence on the dense puzzle
model.learn(total_timesteps=120000, progress_bar=True)
print("--- Training Complete ---")

# ==========================================
# 2. VISUALIZATION & TESTING
# ==========================================

def run_test(n_size, title):
    print(f"\n--- {title} (Grid: {n_size}x{n_size}) ---")

    env = DenseGridEnv(grid_size=n_size)
    env.reset()
    num_agents = env.num_agents
    print(f"Coordinating {num_agents} agents...")

    start_pos = env.agents.copy()

    # Run Simulation
    # Give them plenty of time to organize (Scale steps with grid size)
    sim_steps = n_size * 30

    for _ in range(sim_steps):
        for i in range(num_agents):
            obs = env._get_obs(i)
            action, _ = model.predict(obs, deterministic=True)

            # Execute Move
            me = env.agents[i]
            step = 0.1
            if action == 1: me[1] += step
            elif action == 2: me[1] -= step
            elif action == 3: me[0] -= step
            elif action == 4: me[0] += step
            env.agents[i] = np.clip(me, 0.1, n_size - 0.1)

    # Validate
    success = 0
    collisions = 0
    final_pos = env.agents

    for i, p in enumerate(final_pos):
        # Check if on grid intersection
        dx = abs(round(p[0]) - p[0])
        dy = abs(round(p[1]) - p[1])
        if dx < 0.2 and dy < 0.2:
            success += 1

        # Check collisions
        others = np.delete(final_pos, i, axis=0)
        if len(others) > 0:
            dists = np.linalg.norm(others - p, axis=1)
            if np.min(dists) < 0.3:
                collisions += 1

    print(f"Score: {success}/{num_agents} agents placed.")
    if collisions > 0:
        print(f"Warning: {collisions} potential overlaps.")

    # Plot
    fig, ax = plt.subplots(figsize=(6, 6))
    s = float(n_size)
    ax.set_xlim(0, s); ax.set_ylim(0, s)
    ax.set_xticks(np.arange(0, s+1)); ax.set_yticks(np.arange(0, s+1))
    ax.grid(True, linestyle='-', alpha=0.3)

    # Draw Target Intersections
    for x in range(1, int(s)):
        for y in range(1, int(s)):
            ax.add_patch(plt.Circle((x, y), 0.1, color='red', alpha=0.1))

    # Draw Agents
    # Start positions (faded)
    ax.scatter(start_pos[:,0], start_pos[:,1], c='gray', alpha=0.3, s=30)
    # End positions (solid)
    ax.scatter(final_pos[:,0], final_pos[:,1], c='blue', s=80, edgecolors='white', zorder=3)

    ax.set_title(f"{title}\n{success}/{num_agents} Agents Aligned")
    plt.tight_layout()
    plt.show()

# 1. Verify on Training Size (5x5 -> 16 Agents)
run_test(5, "Verification (5x5)")

# 2. Generalize to Massive Size (7x7 -> 36 Agents)
run_test(7, "Generalization (7x7)")