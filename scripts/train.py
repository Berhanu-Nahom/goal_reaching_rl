"""
Training script for Goal Reaching with Obstacle Avoidance

This script trains a DQN agent to navigate a TurtleBot3 robot
from random start positions to random goal positions while
avoiding a central obstacle.
"""

import os
import sys
import yaml
import numpy as np
import torch
import rclpy
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from agent.dqn_agent import DQNAgent
from environment.goal_env import GoalReachingEnv


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train(config_path='config/dqn_config.yaml', log_dir='logs'):
    """
    Train the DQN agent.
    
    Args:
        config_path (str): Path to configuration file
        log_dir (str): Directory to save logs and models
    """
    # Load configuration
    config = load_config(config_path)
    
    # Create log directory with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(log_dir, f'run_{timestamp}')
    os.makedirs(run_dir, exist_ok=True)
    
    # Save config to log directory
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)
    
    # Initialize TensorBoard writer
    writer = SummaryWriter(run_dir)
    
    # Initialize ROS 2
    rclpy.init()
    
    # Create environment
    print("Initializing environment...")
    env = GoalReachingEnv(config)
    
    # Get state and action dimensions
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    print(f"State size: {state_size}")
    print(f"Action size: {action_size}")
    
    # Create agent
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    agent = DQNAgent(state_size, action_size, config, device)
    
    # Training parameters
    max_episodes = config['schedule']['max_episodes']
    save_frequency = config['schedule']['save_frequency']
    eval_frequency = config['schedule']['eval_frequency']
    eval_episodes = config['schedule']['eval_episodes']
    
    # Training loop
    print(f"\nStarting training for {max_episodes} episodes...")
    print("-" * 50)
    
    best_eval_reward = -float('inf')
    episode_rewards = []
    
    for episode in range(1, max_episodes + 1):
        # Reset environment
        state, info = env.reset()
        episode_reward = 0
        episode_steps = 0
        done = False
        
        # Episode loop
        while not done:
            # Select action
            action = agent.act(state, training=True)
            
            # Execute action
            next_state, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            
            # Store experience and learn
            agent.step(state, action, reward, next_state, terminated)
            
            # Update state and counters
            state = next_state
            episode_reward += reward
            episode_steps += 1
            
            # Spin ROS once to process callbacks
            rclpy.spin_once(env, timeout_sec=0.01)
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Log episode results
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards[-100:])
        
        writer.add_scalar('Training/Episode_Reward', episode_reward, episode)
        writer.add_scalar('Training/Average_Reward_100', avg_reward, episode)
        writer.add_scalar('Training/Episode_Steps', episode_steps, episode)
        writer.add_scalar('Training/Epsilon', agent.epsilon, episode)
        
        # Print progress
        print(f"Episode {episode}/{max_episodes} | "
              f"Reward: {episode_reward:.2f} | "
              f"Avg(100): {avg_reward:.2f} | "
              f"Steps: {episode_steps} | "
              f"Epsilon: {agent.epsilon:.3f} | "
              f"Reason: {step_info.get('termination_reason', 'N/A')}")
        
        # Save model periodically
        if episode % save_frequency == 0:
            model_path = os.path.join(run_dir, f'model_episode_{episode}.pth')
            agent.save(model_path)
        
        # Evaluation
        if episode % eval_frequency == 0:
            print("\n--- Running Evaluation ---")
            eval_reward = evaluate(env, agent, eval_episodes)
            writer.add_scalar('Evaluation/Average_Reward', eval_reward, episode)
            print(f"Evaluation Average Reward: {eval_reward:.2f}")
            print("-" * 50 + "\n")
            
            # Save best model
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                best_model_path = os.path.join(run_dir, 'best_model.pth')
                agent.save(best_model_path)
                print(f"New best model saved! Reward: {eval_reward:.2f}\n")
    
    # Save final model
    final_model_path = os.path.join(run_dir, 'final_model.pth')
    agent.save(final_model_path)
    
    print("\nTraining completed!")
    print(f"Logs and models saved to: {run_dir}")
    
    # Cleanup
    env.close()
    rclpy.shutdown()
    writer.close()


def evaluate(env, agent, num_episodes=5):
    """
    Evaluate the agent without exploration.
    
    Args:
        env: Environment instance
        agent: DQN agent
        num_episodes (int): Number of episodes to evaluate
        
    Returns:
        float: Average reward over evaluation episodes
    """
    eval_rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # Select action (no exploration)
            action = agent.act(state, training=False)
            
            # Execute action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state = next_state
            episode_reward += reward
            
            # Spin ROS
            rclpy.spin_once(env, timeout_sec=0.01)
        
        eval_rewards.append(episode_reward)
        print(f"  Eval Episode {episode + 1}/{num_episodes} | Reward: {episode_reward:.2f}")
    
    return np.mean(eval_rewards)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train DQN agent for goal reaching')
    parser.add_argument('--config', type=str, default='config/dqn_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--log-dir', type=str, default='logs',
                       help='Directory to save logs and models')
    
    args = parser.parse_args()
    
    train(args.config, args.log_dir)
