"""
Utility functions for analyzing and visualizing training results.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from glob import glob


def plot_training_history(log_dir, save_path=None):
    """
    Plot comprehensive training history from TensorBoard logs.
    
    Args:
        log_dir (str): Directory containing TensorBoard event files
        save_path (str): Path to save the plot (optional)
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        print("TensorBoard not installed. Install with: pip install tensorboard")
        return
    
    # Find event files
    event_files = glob(os.path.join(log_dir, 'events.out.tfevents.*'))
    
    if not event_files:
        print(f"No TensorBoard event files found in {log_dir}")
        return
    
    # Load events
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()
    
    # Get available tags
    scalar_tags = ea.Tags()['scalars']
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Progress', fontsize=16, fontweight='bold')
    
    # Plot 1: Episode Reward
    if 'Training/Episode_Reward' in scalar_tags:
        data = ea.Scalars('Training/Episode_Reward')
        steps = [d.step for d in data]
        values = [d.value for d in data]
        axes[0, 0].plot(steps, values, alpha=0.6, linewidth=0.5, label='Episode Reward')
        # Add moving average
        window = min(50, len(values) // 10)
        if window > 1:
            moving_avg = np.convolve(values, np.ones(window)/window, mode='valid')
            axes[0, 0].plot(steps[window-1:], moving_avg, 'r-', linewidth=2, 
                          label=f'MA({window})')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Average Reward (100)
    if 'Training/Average_Reward_100' in scalar_tags:
        data = ea.Scalars('Training/Average_Reward_100')
        steps = [d.step for d in data]
        values = [d.value for d in data]
        axes[0, 1].plot(steps, values, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Average Reward')
        axes[0, 1].set_title('Rolling Average (100 episodes)')
        axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Episode Steps
    if 'Training/Episode_Steps' in scalar_tags:
        data = ea.Scalars('Training/Episode_Steps')
        steps = [d.step for d in data]
        values = [d.value for d in data]
        axes[1, 0].plot(steps, values, alpha=0.6, linewidth=0.5, label='Steps')
        # Add moving average
        window = min(50, len(values) // 10)
        if window > 1:
            moving_avg = np.convolve(values, np.ones(window)/window, mode='valid')
            axes[1, 0].plot(steps[window-1:], moving_avg, 'r-', linewidth=2, 
                          label=f'MA({window})')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Steps')
        axes[1, 0].set_title('Episode Length')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Epsilon Decay
    if 'Training/Epsilon' in scalar_tags:
        data = ea.Scalars('Training/Epsilon')
        steps = [d.step for d in data]
        values = [d.value for d in data]
        axes[1, 1].plot(steps, values, 'purple', linewidth=2)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Epsilon')
        axes[1, 1].set_title('Exploration Rate (Epsilon)')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def analyze_run(log_dir):
    """
    Print comprehensive analysis of a training run.
    
    Args:
        log_dir (str): Directory containing training logs
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        print("TensorBoard not installed. Install with: pip install tensorboard")
        return
    
    # Load events
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()
    
    print("\n" + "=" * 70)
    print(f"Training Analysis: {os.path.basename(log_dir)}")
    print("=" * 70)
    
    # Episode rewards
    if 'Training/Episode_Reward' in ea.Tags()['scalars']:
        data = ea.Scalars('Training/Episode_Reward')
        rewards = [d.value for d in data]
        
        print(f"\nTotal Episodes: {len(rewards)}")
        print(f"\nReward Statistics:")
        print(f"  Mean:   {np.mean(rewards):8.2f}")
        print(f"  Median: {np.median(rewards):8.2f}")
        print(f"  Std:    {np.std(rewards):8.2f}")
        print(f"  Min:    {np.min(rewards):8.2f}")
        print(f"  Max:    {np.max(rewards):8.2f}")
        
        # Success estimation (assuming positive reward = success)
        successes = sum(1 for r in rewards if r > 0)
        success_rate = (successes / len(rewards)) * 100
        print(f"\nEstimated Success Rate: {success_rate:.1f}% ({successes}/{len(rewards)})")
        
        # Learning progress (compare first vs last 100 episodes)
        if len(rewards) >= 200:
            first_100 = np.mean(rewards[:100])
            last_100 = np.mean(rewards[-100:])
            improvement = ((last_100 - first_100) / abs(first_100)) * 100
            print(f"\nLearning Progress:")
            print(f"  First 100 episodes: {first_100:8.2f}")
            print(f"  Last 100 episodes:  {last_100:8.2f}")
            print(f"  Improvement:        {improvement:8.1f}%")
    
    # Episode steps
    if 'Training/Episode_Steps' in ea.Tags()['scalars']:
        data = ea.Scalars('Training/Episode_Steps')
        steps = [d.value for d in data]
        
        print(f"\nEpisode Length:")
        print(f"  Mean:   {np.mean(steps):8.1f}")
        print(f"  Median: {np.median(steps):8.1f}")
        print(f"  Min:    {np.min(steps):8.0f}")
        print(f"  Max:    {np.max(steps):8.0f}")
    
    # Evaluation results
    if 'Evaluation/Average_Reward' in ea.Tags()['scalars']:
        data = ea.Scalars('Evaluation/Average_Reward')
        eval_rewards = [d.value for d in data]
        
        print(f"\nEvaluation Results ({len(eval_rewards)} evaluations):")
        print(f"  Mean:   {np.mean(eval_rewards):8.2f}")
        print(f"  Best:   {np.max(eval_rewards):8.2f}")
        print(f"  Latest: {eval_rewards[-1]:8.2f}")
    
    print("=" * 70 + "\n")


def compare_runs(log_dirs, labels=None):
    """
    Compare multiple training runs.
    
    Args:
        log_dirs (list): List of log directories
        labels (list): Labels for each run (optional)
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        print("TensorBoard not installed. Install with: pip install tensorboard")
        return
    
    if labels is None:
        labels = [os.path.basename(d) for d in log_dirs]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Training Comparison', fontsize=16, fontweight='bold')
    
    for log_dir, label in zip(log_dirs, labels):
        ea = event_accumulator.EventAccumulator(log_dir)
        ea.Reload()
        
        # Plot episode rewards
        if 'Training/Episode_Reward' in ea.Tags()['scalars']:
            data = ea.Scalars('Training/Episode_Reward')
            steps = [d.step for d in data]
            values = [d.value for d in data]
            
            # Moving average
            window = min(50, len(values) // 10)
            if window > 1:
                moving_avg = np.convolve(values, np.ones(window)/window, mode='valid')
                axes[0].plot(steps[window-1:], moving_avg, linewidth=2, label=label)
        
        # Plot average reward
        if 'Training/Average_Reward_100' in ea.Tags()['scalars']:
            data = ea.Scalars('Training/Average_Reward_100')
            steps = [d.step for d in data]
            values = [d.value for d in data]
            axes[1].plot(steps, values, linewidth=2, label=label)
    
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward (MA50)')
    axes[0].set_title('Episode Rewards (Moving Average)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Average Reward (100)')
    axes[1].set_title('Rolling Average Performance')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze training results')
    parser.add_argument('--log-dir', type=str, required=True,
                       help='Path to training log directory')
    parser.add_argument('--plot', action='store_true',
                       help='Generate plots')
    parser.add_argument('--save', type=str,
                       help='Path to save plot')
    
    args = parser.parse_args()
    
    # Print analysis
    analyze_run(args.log_dir)
    
    # Generate plots
    if args.plot:
        plot_training_history(args.log_dir, args.save)
