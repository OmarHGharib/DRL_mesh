from time import time
from Environment import SquareGraphEnv
from dqn_agent import DQNAgent
import numpy as np
import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter
import threading
import sys
import os


def smooth_curve(values, weight=0.9):
    """Exponential moving average for smoothing."""
    smoothed = []
    last = values[0]
    for point in values:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


def plot_training_results(rewards, variances, save_path="training_results.png"):
    """Plot and save training metrics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    episodes = range(1, len(rewards) + 1)
    
    # Plot rewards
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw')
    if len(rewards) > 1:
        smoothed_rewards = smooth_curve(rewards, weight=0.9)
        ax1.plot(episodes, smoothed_rewards, color='blue', linewidth=2, label='Smoothed')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Total Reward per Episode')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot variances
    ax2.plot(episodes, variances, alpha=0.3, color='red', label='Raw')
    if len(variances) > 1:
        smoothed_variances = smooth_curve(variances, weight=0.9)
        ax2.plot(episodes, smoothed_variances, color='red', linewidth=2, label='Smoothed')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Final Variance')
    ax2.set_title('Final Variance per Episode')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training plots saved to {save_path}")
    plt.close()


def check_convergence(variances_history, window_size=50, convergence_threshold=0.00001):
    """
    Check if training has converged based on variance of variances.
    Returns True if the variance has stabilized (low variance of variances over recent episodes).
    """
    if len(variances_history) < window_size:
        return False
    
    recent_variances = variances_history[-window_size:]
    variance_of_variances = np.var(recent_variances)
    
    return variance_of_variances < convergence_threshold


def input_listener(stop_event, visualize_event):
    """Listen for 'q' input to stop training, 'v' to visualize next episode."""
    while not stop_event.is_set():
        try:
            user_input = input()
            if user_input.lower() == 'q':
                stop_event.set()
                print("\nTraining stopped by user.")
            elif user_input.lower() == 'v':
                visualize_event.set()
                print("\nNext episode will be visualized.")
        except:
            pass


def should_render(episode, total_episodes):
    return False
    return (episode + 1) == total_episodes or (episode + 1) == total_episodes // 2


def train_agent(config, stop_event, visualize_event):
    """
    Train a single agent with the given config dict.

    config keys:
        Environment params:
            square_size, move_distance, variance_threshold, max_steps, points_per_edge
        Agent params:
            learning_rate, gamma, epsilon, epsilon_decay, epsilon_min,
            buffer_size, batch_size, target_update_freq
        Training params:
            n_episodes, convergence_window, convergence_threshold,
            best_window, save_improvement_threshold
    """
    # --- Environment defaults ---
    env_params = {
        'square_size': config.get('square_size', 10.0),
        'move_distance': config.get('move_distance', 0.15),
        'variance_threshold': config.get('variance_threshold', 0.01),
        'max_steps': config.get('max_steps', 1000),
    }
    points_per_edge = config.get('points_per_edge', 2)

    env = SquareGraphEnv(**env_params)
    observation, _ = env.reset(options={'n_points': points_per_edge})

    model_base = f"GL{points_per_edge},D{env.move_distance},TH{env.variance_threshold},S{env.max_steps}"
    print(f"\n{'='*60}")
    print(f"Starting training: {model_base}")
    print(f"{'='*60}")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")

    state_size = np.prod(env.observation_space.shape)
    print(f"State size: {state_size}")

    # --- Agent defaults ---
    agent = DQNAgent(
        state_size=state_size,
        n_actions=env.action_space.n,
        learning_rate=config.get('learning_rate', 0.001),
        gamma=config.get('gamma', 0.95),
        epsilon=config.get('epsilon', 1.0),
        epsilon_decay=config.get('epsilon_decay', 0.995),
        epsilon_min=config.get('epsilon_min', 0.01),
        buffer_size=config.get('buffer_size', 1000000),
        batch_size=config.get('batch_size', 64),
        target_update_freq=config.get('target_update_freq', 10),
    )

    # --- Training defaults ---
    n_episodes = config.get('n_episodes', 2000)
    convergence_window = config.get('convergence_window', 100)
    convergence_threshold_train = config.get('convergence_threshold', 0.02)
    best_window = config.get('best_window', 50)
    save_improvement_threshold = config.get('save_improvement_threshold', 0.03)

    writer = SummaryWriter(log_dir=f"runs/{model_base}_{int(time())}")

    rewards_history = []
    variances_history = []
    best_avg_variance = float('inf')
    best_model_path = None

    for episode in range(n_episodes):
        render_this_episode = should_render(episode, n_episodes) or visualize_event.is_set()
        if visualize_event.is_set():
            visualize_event.clear()

        if render_this_episode:
            observation, _ = env.reset(options={'n_points': points_per_edge, 'log_info': True})
        else:
            observation, _ = env.reset(options={'n_points': points_per_edge})

        done = False
        total_reward = 0
        step_count = 0

        while not done:
            action = agent.choose_action(observation)
            next_observation, reward, done, truncated, info = env.step(action)
            agent.update(observation, action, reward, next_observation, done)
            total_reward += reward
            step_count += 1
            observation = next_observation

            if stop_event.is_set():
                done = True
                break

            if render_this_episode:
                env.render()

        agent.decay_epsilon()
        rewards_history.append(total_reward)
        variances_history.append(env.current_variance)

        if len(variances_history) >= best_window:
            avg_variance = np.mean(variances_history[-best_window:])
            improvement = best_avg_variance - avg_variance
            if improvement > save_improvement_threshold:
                if best_model_path and os.path.exists(best_model_path):
                    os.remove(best_model_path)
                best_avg_variance = avg_variance
                best_model_path = f"{model_base},{best_avg_variance:.6f}.pth"
                agent.save(best_model_path)
                print(f"  -> New best model saved! Avg variance (window {best_window}): {avg_variance:.6f} (improvement: {improvement:.6f})")

        print(f"Episode {episode + 1}/{n_episodes} - Total Reward: {total_reward:.2f} - Steps: {step_count} - Epsilon: {agent.epsilon:.3f} - Final Variance: {env.current_variance:.6f}")
        writer.add_scalar('Reward/Total', total_reward, episode + 1)
        writer.add_scalar('Variance/Final', env.current_variance, episode + 1)

        if check_convergence(variances_history, window_size=convergence_window, convergence_threshold=convergence_threshold_train):
            print(f"\nConvergence detected at episode {episode + 1}!")
            print(f"Variance has stabilized with variance of variances: {np.var(variances_history[-convergence_window:]):.8f}")
            break

        if stop_event.is_set():
            break

    print(f"\nTraining completed for {model_base}!")
    final_filename = f"{model_base}_final.pth"
    agent.save(final_filename)
    print(f"Final model saved to {final_filename}")
    print(f"Best model saved to {best_model_path} (avg variance: {best_avg_variance:.6f})")

    plot_training_results(rewards_history, variances_history, save_path=f"{model_base}_results.png")

    writer.close()
    env.close()


def main():
    # ============================================================
    # Define your training configurations here.
    # Each dict can override any environment, agent, or training param.
    # Only the keys you specify will override the defaults.
    # ============================================================
    training_configs = [
        {
            'move_distance': 0.15,
            'variance_threshold': 0.01,
            'max_steps': 1000,
            'points_per_edge': 1,
            # --- Agent ---
            'learning_rate': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01,
            'buffer_size': 1000000,
            'batch_size': 64,
            # --- Training ---
            'n_episodes': 2000,
            'save_improvement_threshold': 0.01,
        },
        {
            'move_distance': 0.15,
            'variance_threshold': 0.01,
            'max_steps': 1000,
            'points_per_edge': 2,
            # --- Agent ---
            'learning_rate': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01,
            'buffer_size': 1000000,
            'batch_size': 64,
            # --- Training ---
            'n_episodes': 2000,
            'save_improvement_threshold': 0.01,
        },
        {
            'move_distance': 0.15,
            'variance_threshold': 0.01,
            'max_steps': 1000,
            'points_per_edge': 3,
            # --- Agent ---
            'learning_rate': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01,
            'buffer_size': 1000000,
            'batch_size': 64,
            # --- Training ---
            'n_episodes': 2000,
            'save_improvement_threshold': 0.01,
        },
        {
            'move_distance': 0.15,
            'variance_threshold': 0.01,
            'max_steps': 1000,
            'points_per_edge': 4,
            # --- Agent ---
            'learning_rate': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01,
            'buffer_size': 1000000,
            'batch_size': 64,
            # --- Training ---
            'n_episodes': 2000,
            'save_improvement_threshold': 0.01,
        },        
        {
            'move_distance': 0.15,
            'variance_threshold': 0.01,
            'max_steps': 1000,
            'points_per_edge': 5,
            # --- Agent ---
            'learning_rate': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01,
            'buffer_size': 1000000,
            'batch_size': 64,
            # --- Training ---
            'n_episodes': 2000,
            'save_improvement_threshold': 0.01,
        },
        
        
        
        # Add more configs as needed...
    ]

    # Shared stop/visualize events across all runs
    stop_event = threading.Event()
    visualize_event = threading.Event()
    input_thread = threading.Thread(target=input_listener, args=(stop_event, visualize_event), daemon=True)
    input_thread.start()

    for i, config in enumerate(training_configs):
        print(f"\n{'#'*60}")
        print(f"# Training run {i + 1} / {len(training_configs)}")
        print(f"{'#'*60}")

        train_agent(config, stop_event, visualize_event)

        if stop_event.is_set():
            print("\nUser requested stop. Skipping remaining training runs.")
            break

    print("\nAll training runs finished!")


if __name__ == "__main__":
    main()
