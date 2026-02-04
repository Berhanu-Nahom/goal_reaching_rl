# Quick Start Guide

## Running Your First Training Session

### Method 1: Direct Python Execution (Recommended for Development)

#### Step 1: Start Gazebo with the Environment

Open a terminal in WSL:

```bash
cd ~/Documents/goal_reaching

# Source ROS 2
source /opt/ros/humble/setup.bash

# Set TurtleBot3 model
export TURTLEBOT3_MODEL=waffle_pi

# Launch Gazebo with our custom world
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
```

**Note**: Since we have a custom world, you may need to modify the launch or use:

```bash
# Alternative: Launch Gazebo manually
gazebo --verbose gazebo/worlds/obstacle_world.world
```

Then in another terminal, spawn the robot:

```bash
ros2 run gazebo_ros spawn_entity.py -entity turtlebot3_waffle_pi \
    -topic robot_description -x -2.0 -y 0.0 -z 0.01
```

#### Step 2: Start Training

Open a **new terminal**:

```bash
cd ~/Documents/goal_reaching

# Source ROS 2
source /opt/ros/humble/setup.bash

# Set TurtleBot3 model
export TURTLEBOT3_MODEL=waffle_pi

# Add project to Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Start training
python3 scripts/train.py
```

**Optional arguments:**
```bash
# Custom config and log directory
python3 scripts/train.py --config config/dqn_config.yaml --log-dir logs
```

### Method 2: Using ROS 2 Launch (If Built as ROS Package)

```bash
cd ~/ros2_ws
colcon build --packages-select goal_reaching
source install/setup.bash

# Launch training (combines Gazebo + training)
ros2 launch goal_reaching training.launch.py
```

---

## Monitoring Training Progress

### Using TensorBoard

While training is running, open a new terminal:

```bash
cd ~/Documents/goal_reaching

# Launch TensorBoard
tensorboard --logdir logs

# Open browser and go to: http://localhost:6006
```

You'll see:
- **Episode Reward**: Reward per episode
- **Average Reward (100)**: Rolling average of last 100 episodes
- **Episode Steps**: Steps taken per episode
- **Epsilon**: Exploration rate (should decay over time)
- **Evaluation Reward**: Performance without exploration

### Expected Training Behavior

**Initial Episodes (1-100):**
- Random exploration (epsilon = 1.0)
- Frequent collisions
- Negative rewards
- Learning basic obstacle avoidance

**Mid Training (100-500):**
- Epsilon decaying to 0.05
- Robot starts reaching goal occasionally
- Positive rewards appearing
- Learning efficient paths

**Late Training (500-1000):**
- Consistent goal reaching (if learning well)
- High success rate
- Rewards stabilizing
- Epsilon at minimum

---

## What to Expect During Training

### Console Output

```
Episode 1/1000 | Reward: -100.50 | Avg(100): -100.50 | Steps: 45 | Epsilon: 0.998 | Reason: collision
Episode 2/1000 | Reward: -98.20 | Avg(100): -99.35 | Steps: 52 | Epsilon: 0.996 | Reason: collision
...
Episode 100/1000 | Reward: 150.30 | Avg(100): -25.40 | Steps: 125 | Epsilon: 0.800 | Reason: goal_reached

--- Running Evaluation ---
  Eval Episode 1/5 | Reward: 135.20
  Eval Episode 2/5 | Reward: -100.00
  ...
Evaluation Average Reward: 85.40
-------------------------------------------------

Episode 500/1000 | Reward: 195.40 | Avg(100): 145.60 | Steps: 98 | Epsilon: 0.050 | Reason: goal_reached
```

### Saved Files

Training creates:
```
logs/
└── run_YYYYMMDD_HHMMSS/
    ├── config.yaml              # Copy of configuration used
    ├── best_model.pth          # Best performing model
    ├── final_model.pth         # Model at end of training
    ├── model_episode_50.pth    # Checkpoints every 50 episodes
    ├── model_episode_100.pth
    ├── ...
    └── events.out.tfevents.*   # TensorBoard logs
```

---

## Evaluating a Trained Model

After training completes (or while it's still running):

```bash
cd ~/Documents/goal_reaching

# Source ROS 2
source /opt/ros/humble/setup.bash
export TURTLEBOT3_MODEL=waffle_pi

# Evaluate best model
python3 scripts/evaluate.py --model-path logs/run_20260204_123456/best_model.pth --episodes 20
```

### Evaluation Output

```
Episode 1/20
  Start: (-2.45, 1.32)
  Goal:  (2.78, -0.89)
  Result: ✓ SUCCESS | Reward: 185.40 | Steps: 112

Episode 2/20
  Start: (2.10, -1.88)
  Goal:  (-2.34, 1.05)
  Result: ✗ COLLISION | Reward: -100.00 | Steps: 67
...

======================================================================
EVALUATION RESULTS
======================================================================
Success Rate:    75.0% (15/20)
Collision Rate:  15.0% (3/20)
Timeout Rate:    10.0% (2/20)

Average Reward:  145.30 ± 45.20
Average Steps:   118.5 ± 25.3

Best Reward:     198.50
Worst Reward:    -100.00

Successful Episodes - Avg Steps: 105.2
======================================================================

Plot saved to: logs/run_20260204_123456/evaluation_results.png
```

---

## Modifying Training Parameters

Edit `config/dqn_config.yaml`:

### Speed Up Training (Less Accurate)
```yaml
training:
  learning_rate: 0.001      # Increase (faster learning, less stable)
  batch_size: 128           # Increase (faster updates)

schedule:
  max_episodes: 500         # Reduce total episodes
  epsilon_decay_episodes: 250  # Faster exploration decay
```

### Improve Stability (Slower)
```yaml
training:
  learning_rate: 0.00005    # Decrease (more stable)
  batch_size: 32            # Decrease (more gradient updates)
  
schedule:
  max_episodes: 2000        # More episodes
  epsilon_decay_episodes: 1000  # Slower decay
```

### Adjust Robot Behavior
```yaml
actions:
  forward:
    linear_x: 0.20          # Faster forward movement
  turn_left:
    angular_z: 0.7          # Sharper turns
```

### Modify Rewards
```yaml
rewards:
  goal_reached: 300.0       # Higher goal reward
  collision: -150.0         # Harsher penalty
  step_penalty: -0.2        # Encourage faster completion
  progress_scale: 100.0     # Reward moving toward goal more
```

---

## Troubleshooting

### Robot Not Moving
**Check topics:**
```bash
ros2 topic list
ros2 topic echo /cmd_vel
```

**Manually test movement:**
```bash
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.15}, angular: {z: 0.0}}" --once
```

### Training Very Slow
- **Reduce simulation resolution**: Edit Gazebo world file
- **Use smaller network**: Reduce hidden layers in config
- **Increase update frequency**: Change `update_frequency` in config

### Robot Always Colliding
- **Increase collision threshold**: Make collision detection less sensitive
- **Decrease forward velocity**: Slower movement gives more reaction time
- **Increase initial exploration**: Keep epsilon high longer

### Not Reaching Goal
- **Increase progress reward**: Make approaching goal more rewarding
- **Reduce step penalty**: Don't discourage longer paths as much
- **Train longer**: Some tasks need 1500+ episodes

### Gazebo Crashes
```bash
# Kill all Gazebo processes
pkill -9 gazebo
pkill -9 gzserver
pkill -9 gzclient

# Restart
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
```

---

## Next Steps

1. **Visualize Training**: Use TensorBoard to monitor progress
2. **Tune Hyperparameters**: Experiment with different configurations
3. **Extend the Environment**: Add more obstacles or dynamic obstacles
4. **Try Advanced Algorithms**: Implement Double DQN or Dueling DQN
5. **Transfer to Real Robot**: Deploy trained model on physical TurtleBot3

Happy training! 🤖🎯
