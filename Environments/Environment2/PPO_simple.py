import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.optimize import linear_sum_assignment
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
import time
from IPython.display import clear_output

# ==========================================
# 1. THE ENVIRONMENT
# ==========================================
class PointMoverEnv(gym.Env):
    def __init__(self):
        super(PointMoverEnv, self).__init__()
        
        # Grid Size: 3x3
        self.square_size = 3.0
        
        # Defined Targets: Intersections at (1,1), (1,2), (2,1), (2,2)
        self.targets = np.array([
            [1.0, 1.0],
            [1.0, 2.0],
            [2.0, 1.0],
            [2.0, 2.0]
        ], dtype=np.float32)

        # Action: Velocity (dx, dy) for 4 points. 
        # Range: [-0.1, 0.1] (speed limit)
        self.action_space = spaces.Box(low=-0.1, high=0.1, shape=(8,), dtype=np.float32)

        # Observation: Position (x, y) for 4 points.
        self.observation_space = spaces.Box(low=0, high=self.square_size, shape=(8,), dtype=np.float32)

        self.state = None
        self.max_steps = 100  # Give them enough time to cross the map
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Randomize start positions
        self.state = self.np_random.uniform(low=0, high=self.square_size, size=(4, 2)).astype(np.float32)
        self.current_step = 0
        return self.state.flatten(), {}

    def step(self, action):
        self.current_step += 1
        
        # 1. Move Points
        movements = action.reshape(4, 2)
        self.state += movements
        
        # Clip to stay inside the 3x3 square
        self.state = np.clip(self.state, 0, self.square_size)

        # 2. Calculate Costs (Distance to targets)
        # Matrix: Distances between every point (row) and every target (col)
        cost_matrix = np.linalg.norm(self.state[:, None] - self.targets[None, :], axis=2)
        
        # Hungarian Algorithm: Find optimal assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        total_distance = cost_matrix[row_ind, col_ind].sum()
        
        # 3. Reward Function
        # Base Reward: Negative Distance (Minimize distance)
        reward = -total_distance
        
        # Bonus: If a point is very close (<0.1) to its assigned target, give a bonus.
        # This helps them "stick" to the target.
        assigned_distances = cost_matrix[row_ind, col_ind]
        successful_points = np.sum(assigned_distances < 0.1)
        reward += (successful_points * 2.0) # Large bonus for locking in

        # 4. Check Termination
        # Done if all points are within 0.05 distance of their targets
        terminated = np.all(assigned_distances < 0.05)
        truncated = self.current_step >= self.max_steps

        return self.state.flatten(), reward, terminated, truncated, {}

# ==========================================
# 2. TRAINING
# ==========================================

# Create Env
env = PointMoverEnv()

# Initialize PPO Agent
model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003)

print("Starting Training (100,000 steps)...")
# Training for 100k steps ensures convergence
model.learn(total_timesteps=100000)
print("Training Finished.")

# ==========================================
# 3. VISUALIZATION / TEST
# ==========================================

def visualize_result(model, env):
    obs, _ = env.reset()
    points = obs.reshape(4, 2)
    
    print("Initial Positions:\n", points)
    
    # Setup Plot
    fig, ax = plt.subplots(figsize=(6,6))
    
    # Run simulation loop
    for step in range(60): # Run for 60 steps
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, _ = env.step(action)
        points = obs.reshape(4, 2)
        
        # Clear and Redraw
        ax.clear()
        
        # Draw 3x3 Grid
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
        ax.grid(True, which='both')
        ax.set_xticks([0, 1, 2, 3])
        ax.set_yticks([0, 1, 2, 3])
        
        # Draw Targets (Red X)
        targets = env.targets
        ax.scatter(targets[:, 0], targets[:, 1], c='red', s=150, marker='x', label='Targets')
        
        # Draw Agents (Blue Dots)
        ax.scatter(points[:, 0], points[:, 1], c='blue', s=100, label='Agents')
        
        ax.set_title(f"Step: {step+1}")
        
        # Update display
        # If using Jupyter, use display(fig) + clear_output
        # If using local script, use plt.pause
        try:
            plt.draw()
            plt.pause(0.1)
        except:
            pass
            
        if done:
            print(f"Success! All targets reached at step {step+1}")
            break
    
    plt.show()
    print("Final Positions:\n", points)

# Run the visualization
visualize_result(model, env)