from Environment import SquareGraphEnv
from dqn_agent import DQNAgent
import numpy as np
import sys


def main():
    # Check if model path is provided
    if len(sys.argv) < 2:
        print("Usage: python test_dqn.py <model_path>")
        print("Example: python test_dqn.py dqn_model.pth")
        sys.exit(1)
    
    model_path = sys.argv[1]
    
    # Test parameters (modify these as needed)
    points_per_edge = 2  # MUST match training
    n_test_episodes = 5
    square_size = 10.0
    move_distance = 0.1  # MUST match training
    variance_threshold = 0.01  # MUST match training
    max_steps = 1000
    
    # Create environment
    env = SquareGraphEnv(
        square_size=square_size,
        move_distance=move_distance,
        variance_threshold=variance_threshold,
        max_steps=max_steps
    )
    
    observation, _ = env.reset(options={'n_points': points_per_edge})
    
    # Calculate state size
    state_size = np.prod(env.observation_space.shape)
    
    print("="*60)
    print("TESTING DQN AGENT")
    print("="*60)
    print(f"Model: {model_path}")
    print(f"Points per edge: {points_per_edge}")
    print(f"Test episodes: {n_test_episodes}")
    print(f"State size: {state_size}")
    print(f"Action space: {env.action_space.n}")
    print("="*60)
    
    # Create agent
    agent = DQNAgent(
        state_size=state_size,
        n_actions=env.action_space.n,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=0.00,  # No exploration during testing
        epsilon_decay=1.0,
        epsilon_min=0.00,
        buffer_size=1000,
        batch_size=16,
        target_update_freq=10
    )
    
    # Load trained model
    print(f"\nLoading model from {model_path}...")
    try:
        agent.load(model_path)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Test the agent
    total_rewards = []
    final_variances = []
    total_steps = []
    
    for episode in range(n_test_episodes):
        observation, _ = env.reset(options={'n_points': points_per_edge, 'log_info': True})
        done = False
        truncated = False
        total_reward = 0
        step_count = 0
        
        print(f"\n--- Test Episode {episode + 1}/{n_test_episodes} ---")
        print(f"Initial Variance: {env.current_variance:.6f}")
        
        while not (done or truncated):
            # Choose action (greedy, no exploration)
            action = agent.choose_action(observation)
            
            # Take action
            next_observation, reward, done, truncated, info = env.step(action)
            
            total_reward += reward
            step_count += 1
            observation = next_observation

            print(f"Action = {action}")
            
            # Debug: print every 100 steps
            if step_count % 10 == 0:
                print(f"  Step {step_count}: Variance={env.current_variance:.6f}, Reward={reward:.2f}")
            
            # Render every episode during testing
            env.render()
        
        total_rewards.append(total_reward)
        final_variances.append(env.current_variance)
        total_steps.append(step_count)
        
        print(f"Total Reward: {total_reward:.2f}")
        print(f"Steps: {step_count}")
        print(f"Final Variance: {env.current_variance:.6f}")
        print(f"Done: {done}, Truncated: {truncated}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Average Steps: {np.mean(total_steps):.2f} ± {np.std(total_steps):.2f}")
    print(f"Average Final Variance: {np.mean(final_variances):.6f} ± {np.std(final_variances):.6f}")
    print(f"Best Reward: {np.max(total_rewards):.2f}")
    print(f"Worst Reward: {np.min(total_rewards):.2f}")
    print(f"Best Variance: {np.min(final_variances):.6f}")
    print(f"Worst Variance: {np.max(final_variances):.6f}")
    print("="*60)
    
    env.close()


if __name__ == "__main__":
    main()
