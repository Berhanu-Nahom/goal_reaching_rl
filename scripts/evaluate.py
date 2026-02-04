"""
Evaluation script for trained DQN agent

This script loads a trained model and evaluates it on the
goal reaching task, providing detailed statistics and visualization.
"""

import os
import sys
import yaml
import numpy as np
import torch
import rclpy
import matplotlib.pyplot as plt
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from agent.dqn_agent import DQNAgent
from environment.goal_env import GoalReachingEnv


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def evaluate(model_path, config_path='config/dqn_config.yaml', num_episodes=10, render=False):
    """
    Evaluate a trained DQN agent.
    
    Args:
        model_path (str): Path to trained model
        config_path (str): Path to configuration file
        num_episodes (int): Number of episodes to evaluate
        render (bool): Whether to render (not implemented for Gazebo)
    """
    # Load configuration
    config = load_config(config_path)
    
    # Initialize ROS 2
    rclpy.init()
    
    # Create environment
    print("Initializing environment...")
    env = GoalReachingEnv(config)
    
    # Get state and action dimensions
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    # Create agent
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    agent = DQNAgent(state_size, action_size, config, device)
    
    # Load trained model
    print(f"Loading model from {model_path}...")
    agent.load(model_path)
    agent.epsilon = 0.0  # No exploration during evaluation
    
    # Evaluation metrics
    episode_rewards = []
    episode_steps = []
    success_count = 0
    collision_count = 0
    timeout_count = 0
    
    print(f"\nEvaluating for {num_episodes} episodes...")
    print("-" * 70)
    
    for episode in range(1, num_episodes + 1):
        state, info = env.reset()
        episode_reward = 0
        step_count = 0
        done = False
        
        print(f"\nEpisode {episode}/{num_episodes}")
        print(f"  Start: ({info['start_position'][0]:.2f}, {info['start_position'][1]:.2f})")
        print(f"  Goal:  ({info['goal_position'][0]:.2f}, {info['goal_position'][1]:.2f})")
        
        # Episode loop
        while not done:
            # Select action (greedy)
            action = agent.act(state, training=False)
            
            # Execute action
            next_state, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            
            state = next_state
            episode_reward += reward
            step_count += 1
            
            # Spin ROS
            rclpy.spin_once(env, timeout_sec=0.01)
        
        # Record results
        episode_rewards.append(episode_reward)
        episode_steps.append(step_count)
        
        termination_reason = step_info.get('termination_reason', 'unknown')
        
        if termination_reason == 'goal_reached':
            success_count += 1
            status = "✓ SUCCESS"
        elif termination_reason == 'collision':
            collision_count += 1
            status = "✗ COLLISION"
        else:
            timeout_count += 1
            status = "⧗ TIMEOUT"
        
        print(f"  Result: {status} | Reward: {episode_reward:.2f} | Steps: {step_count}")
    
    # Calculate statistics
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    
    success_rate = (success_count / num_episodes) * 100
    collision_rate = (collision_count / num_episodes) * 100
    timeout_rate = (timeout_count / num_episodes) * 100
    
    print(f"Success Rate:    {success_rate:.1f}% ({success_count}/{num_episodes})")
    print(f"Collision Rate:  {collision_rate:.1f}% ({collision_count}/{num_episodes})")
    print(f"Timeout Rate:    {timeout_rate:.1f}% ({timeout_count}/{num_episodes})")
    print(f"\nAverage Reward:  {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Steps:   {np.mean(episode_steps):.1f} ± {np.std(episode_steps):.1f}")
    print(f"\nBest Reward:     {np.max(episode_rewards):.2f}")
    print(f"Worst Reward:    {np.min(episode_rewards):.2f}")
    
    if success_count > 0:
        success_steps = [episode_steps[i] for i in range(num_episodes) 
                        if episode_rewards[i] > 0]  # Assuming successful episodes have positive reward
        print(f"\nSuccessful Episodes - Avg Steps: {np.mean(success_steps):.1f}")
    
    print("=" * 70)
    
    # Plot results
    plot_results(episode_rewards, episode_steps, model_path)
    
    # Cleanup
    env.close()
    rclpy.shutdown()
    
    return {
        'success_rate': success_rate,
        'average_reward': np.mean(episode_rewards),
        'average_steps': np.mean(episode_steps),
        'episode_rewards': episode_rewards,
        'episode_steps': episode_steps
    }


def plot_results(rewards, steps, model_path):
    """
    Plot evaluation results.
    
    Args:
        rewards (list): Episode rewards
        steps (list): Episode steps
        model_path (str): Path to model (for saving plot)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot rewards
    axes[0].plot(rewards, marker='o', linestyle='-', linewidth=1, markersize=4)
    axes[0].axhline(y=np.mean(rewards), color='r', linestyle='--', 
                   label=f'Mean: {np.mean(rewards):.2f}')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].set_title('Episode Rewards')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot steps
    axes[1].plot(steps, marker='s', linestyle='-', linewidth=1, markersize=4, color='green')
    axes[1].axhline(y=np.mean(steps), color='r', linestyle='--', 
                   label=f'Mean: {np.mean(steps):.1f}')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Steps')
    axes[1].set_title('Episode Steps')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_dir = os.path.dirname(model_path)
    plot_path = os.path.join(plot_dir, 'evaluation_results.png')
    plt.savefig(plot_path, dpi=150)
    print(f"\nPlot saved to: {plot_path}")
    
    plt.show()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate trained DQN agent')
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained model file')
    parser.add_argument('--config', type=str, default='config/dqn_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--episodes', type=int, default=10,
                       help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true',
                       help='Render episodes (Gazebo GUI)')
    
    args = parser.parse_args()
    
    evaluate(args.model_path, args.config, args.episodes, args.render)
