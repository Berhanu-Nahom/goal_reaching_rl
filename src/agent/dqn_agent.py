"""
Deep Q-Network (DQN) Agent

Implements DQN algorithm with:
- Q-network and target network
- Experience replay
- Epsilon-greedy exploration
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from .replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """Q-Network (Policy) Model."""
    
    def __init__(self, state_size, action_size, hidden_layers=[256, 256]):
        """
        Initialize parameters and build model.
        
        Args:
            state_size (int): Dimension of each state
            action_size (int): Dimension of each action
            hidden_layers (list): List of hidden layer sizes
        """
        super(QNetwork, self).__init__()
        
        # Build network layers
        layers = []
        input_size = state_size
        
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(input_size, action_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, state):
        """Build a network that maps state -> action values."""
        return self.network(state)


class DQNAgent:
    """Interacts with and learns from the environment."""
    
    def __init__(self, state_size, action_size, config, device='cuda'):
        """
        Initialize a DQN Agent.
        
        Args:
            state_size (int): Dimension of each state
            action_size (int): Dimension of each action
            config (dict): Configuration dictionary with hyperparameters
            device (str): Device to use for training ('cuda' or 'cpu')
        """
        self.state_size = state_size
        self.action_size = action_size
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Hyperparameters
        self.gamma = config['training']['gamma']
        self.learning_rate = config['training']['learning_rate']
        self.batch_size = config['training']['batch_size']
        self.update_frequency = config['training']['update_frequency']
        self.target_update_freq = config['training']['target_update_freq']
        
        # Exploration parameters
        self.epsilon = config['exploration']['epsilon_start']
        self.epsilon_end = config['exploration']['epsilon_end']
        self.epsilon_decay = (config['exploration']['epsilon_start'] - 
                             config['exploration']['epsilon_end']) / \
                            config['exploration']['epsilon_decay_episodes']
        
        # Q-Networks
        hidden_layers = config['network']['hidden_layers']
        self.qnetwork_local = QNetwork(state_size, action_size, hidden_layers).to(self.device)
        self.qnetwork_target = QNetwork(state_size, action_size, hidden_layers).to(self.device)
        self.qnetwork_target.load_state_dict(self.qnetwork_local.state_dict())
        self.qnetwork_target.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=self.learning_rate)
        
        # Replay memory
        buffer_size = config['training']['buffer_size']
        self.memory = ReplayBuffer(buffer_size)
        
        # Training step counter
        self.t_step = 0
    
    def step(self, state, action, reward, next_state, done):
        """
        Save experience in replay memory, and use random sample from buffer to learn.
        
        Args:
            state: Current state
            action (int): Action taken
            reward (float): Reward received
            next_state: Next state
            done (bool): Whether episode terminated
        """
        # Save experience in replay memory
        self.memory.push(state, action, reward, next_state, done)
        
        # Learn every update_frequency time steps
        self.t_step = (self.t_step + 1) % self.update_frequency
        if self.t_step == 0:
            # If enough samples are available in memory, get random subset and learn
            if self.memory.is_ready(self.batch_size):
                experiences = self.memory.sample(self.batch_size)
                self._learn(experiences)
    
    def act(self, state, training=True):
        """
        Returns actions for given state as per current policy.
        
        Args:
            state (array_like): Current state
            training (bool): Whether in training mode (epsilon-greedy)
            
        Returns:
            int: Selected action
        """
        state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        self.qnetwork_local.train()
        
        # Epsilon-greedy action selection
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)
        else:
            return action_values.cpu().numpy().argmax()
    
    def _learn(self, experiences):
        """
        Update value parameters using given batch of experience tuples.
        
        Args:
            experiences (tuple): Tuple of (s, a, r, s', done) tuples
        """
        states, actions, rewards, next_states, dones = experiences
        
        # Convert to tensors
        states = torch.from_numpy(states).float().to(self.device)
        actions = torch.from_numpy(actions).long().to(self.device)
        rewards = torch.from_numpy(rewards).float().to(self.device)
        next_states = torch.from_numpy(next_states).float().to(self.device)
        dones = torch.from_numpy(dones).float().to(self.device)
        
        # Get max predicted Q values (for next states) from target model
        Q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0]
        
        # Compute Q targets for current states 
        Q_targets = rewards + (self.gamma * Q_targets_next * (1 - dones))
        
        # Get expected Q values from local model
        Q_expected = self.qnetwork_local(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute loss
        loss = nn.MSELoss()(Q_expected, Q_targets)
        
        # Minimize the loss
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.qnetwork_local.parameters(), 1.0)
        self.optimizer.step()
        
        # Update target network
        if self.t_step % self.target_update_freq == 0:
            self._soft_update(self.qnetwork_local, self.qnetwork_target)
    
    def _soft_update(self, local_model, target_model, tau=1.0):
        """
        Soft update model parameters (hard update for standard DQN).
        θ_target = τ*θ_local + (1 - τ)*θ_target
        
        Args:
            local_model: PyTorch model (weights will be copied from)
            target_model: PyTorch model (weights will be copied to)
            tau (float): Interpolation parameter (1.0 for hard update)
        """
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)
    
    def decay_epsilon(self):
        """Decay epsilon after each episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay)
    
    def save(self, filepath):
        """
        Save model checkpoint.
        
        Args:
            filepath (str): Path to save the model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        checkpoint = {
            'qnetwork_state_dict': self.qnetwork_local.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            't_step': self.t_step
        }
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """
        Load model checkpoint.
        
        Args:
            filepath (str): Path to load the model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.qnetwork_local.load_state_dict(checkpoint['qnetwork_state_dict'])
        self.qnetwork_target.load_state_dict(checkpoint['qnetwork_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_end)
        self.t_step = checkpoint.get('t_step', 0)
        print(f"Model loaded from {filepath}")
