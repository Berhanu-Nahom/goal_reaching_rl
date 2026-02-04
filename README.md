# Goal Reaching with Obstacle Avoidance using Deep Reinforcement Learning

## Project Overview
This project implements a reinforcement learning-based navigation system for a TurtleBot3 Waffle Pi robot in a Gazebo simulation environment. The robot learns to autonomously navigate from a random starting position to a random goal position while avoiding static obstacles using only local LiDAR sensor data and odometry.

## Key Features
- **Robot**: TurtleBot3 Waffle Pi with LiDAR sensor
- **Environment**: Custom Gazebo world with random start/goal positions and obstacle
- **RL Algorithm**: Deep Q-Network (DQN) with experience replay
- **State Space**: LiDAR readings + relative goal position (distance & angle)
- **Action Space**: 4 discrete actions (forward, turn left+forward, turn right+forward, stop)
- **Reward Function**: Progress toward goal, collision penalty, efficiency bonus

## Project Structure
```
goal_reaching/
├── config/                  # Configuration files
│   ├── dqn_config.yaml     # DQN hyperparameters
│   └── training_config.yaml # Training parameters
├── gazebo/                  # Gazebo world and model files
│   ├── worlds/             # Simulation worlds
│   └── models/             # Custom models
├── launch/                  # ROS 2 launch files
│   ├── gazebo_world.launch.py
│   └── training.launch.py
├── scripts/                 # Main execution scripts
│   ├── train.py            # Training script
│   └── evaluate.py         # Evaluation script
├── src/                     # Source code
│   ├── environment/        # Gymnasium environment
│   │   ├── __init__.py
│   │   └── goal_env.py
│   ├── agent/              # DQN agent
│   │   ├── __init__.py
│   │   ├── dqn_agent.py
│   │   └── replay_buffer.py
│   └── utils/              # Utilities
│       ├── __init__.py
│       ├── state_processor.py
│       └── logger.py
├── package.xml              # ROS 2 package manifest
├── setup.py                 # Python package setup
└── README.md
```

## Installation
1. Ensure ROS 2 Humble, Gazebo, and all dependencies are installed (see PACKAGE_STATUS.md)
2. Install TurtleBot3 packages:
```bash
sudo apt install ros-humble-turtlebot3*
```
3. Set TurtleBot3 model:
```bash
echo "export TURTLEBOT3_MODEL=waffle_pi" >> ~/.bashrc
source ~/.bashrc
```

## Usage

### Training
```bash
ros2 launch goal_reaching training.launch.py
# or
python3 scripts/train.py
```

### Evaluation
```bash
python3 scripts/evaluate.py --model-path logs/best_model.pth --episodes 10
```

## Technical Details

### State Space
- **LiDAR**: 24 uniformly sampled distance readings (from 360 readings)
- **Goal Info**: Relative distance to goal, relative angle to goal
- **Total**: 26-dimensional continuous state vector

### Action Space
- **0**: Move forward (linear_x = 0.15 m/s)
- **1**: Turn left + move forward (linear_x = 0.1 m/s, angular_z = 0.5 rad/s)
- **2**: Turn right + move forward (linear_x = 0.1 m/s, angular_z = -0.5 rad/s)
- **3**: Stop (linear_x = 0.0, angular_z = 0.0)

### Reward Function
- **Goal reached** (+200): Distance to goal < 0.3m
- **Collision** (-100): LiDAR detects obstacle < 0.2m
- **Progress reward**: Change in distance to goal × scaling factor
- **Time penalty** (-0.1): Small penalty per step to encourage efficiency
- **Episode truncation**: Max 500 steps per episode

### DQN Architecture
- Input: 26-dimensional state vector
- Hidden layers: [256, 256] with ReLU activation
- Output: 4 Q-values (one per action)
- Optimizer: Adam (lr=0.0001)
- Experience replay buffer: 50,000 transitions
- Target network update frequency: Every 1000 steps

## Training Parameters
- Episodes: 1000
- Batch size: 64
- Gamma (discount): 0.99
- Epsilon: 1.0 → 0.05 (linear decay over 500 episodes)
- Update frequency: Every 4 steps

## Author
Nahom - February 2026
