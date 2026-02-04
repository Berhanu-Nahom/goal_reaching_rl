# Setup and Installation Guide

## Prerequisites

Ensure you have the following installed (as confirmed in PACKAGE_STATUS.md):
- ✅ Ubuntu 22.04 (with WSL if on Windows)
- ✅ ROS 2 Humble
- ✅ Gazebo 11.10.2
- ✅ Python 3.10
- ✅ PyTorch 2.9.1 with CUDA
- ✅ Gymnasium 1.2.2
- ✅ All packages listed in PACKAGE_STATUS.md

## Step 1: Install TurtleBot3 Packages

```bash
# Install TurtleBot3 packages
sudo apt update
sudo apt install ros-humble-turtlebot3*

# Set TurtleBot3 model environment variable
echo 'export TURTLEBOT3_MODEL=waffle_pi' >> ~/.bashrc
source ~/.bashrc
```

## Step 2: Install Additional Python Dependencies

```bash
# Navigate to project directory
cd ~/Documents/goal_reaching

# Install Python dependencies
pip3 install pyyaml tensorboard
```

## Step 3: Set Up ROS 2 Workspace (Optional)

If you want to use this as a ROS 2 package:

```bash
# Create ROS 2 workspace
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src

# Link or copy the project
ln -s ~/Documents/goal_reaching goal_reaching

# Build the workspace
cd ~/ros2_ws
colcon build --symlink-install

# Source the workspace
source ~/ros2_ws/install/setup.bash
echo 'source ~/ros2_ws/install/setup.bash' >> ~/.bashrc
```

## Step 4: Verify Installation

```bash
# Check ROS 2 installation
ros2 pkg list | grep turtlebot3

# Check Python packages
python3 -c "import torch; import gymnasium; import yaml; print('All imports successful!')"

# Verify CUDA (if using GPU)
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Step 5: Test Gazebo and TurtleBot3

```bash
# Launch TurtleBot3 in empty world (test)
ros2 launch turtlebot3_gazebo empty_world.launch.py

# In another terminal, test velocity commands
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.1}, angular: {z: 0.0}}" --once

# Kill Gazebo
pkill -9 gazebo
```

## Project Structure

After setup, your project should look like:

```
goal_reaching/
├── config/
│   └── dqn_config.yaml          # Hyperparameters
├── gazebo/
│   └── worlds/
│       └── obstacle_world.world # Gazebo world  
├── launch/
│   └── gazebo_world.launch.py   # Launch file
├── scripts/
│   ├── train.py                 # Training script
│   └── evaluate.py              # Evaluation script
├── src/
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── dqn_agent.py        # DQN implementation
│   │   └── replay_buffer.py    # Experience replay
│   ├── environment/
│   │   ├── __init__.py
│   │   └── goal_env.py         # Gymnasium environment
│   └── utils/
│       └── __init__.py
├── package.xml                  # ROS 2 package manifest
├── setup.py                     # Python package setup
├── README.md                    # Project overview
├── SETUP_GUIDE.md              # This file
└── PACKAGE_STATUS.md           # Package installation status
```

## Common Issues and Solutions

### Issue 1: Gazebo not found
```bash
# Check if Gazebo is installed
gazebo --version

# If not, install:
sudo apt install gazebo11
```

### Issue 2: TurtleBot3 model not found
```bash
# Make sure TURTLEBOT3_MODEL is set
echo $TURTLEBOT3_MODEL

# Should output: waffle_pi
# If not, set it:
export TURTLEBOT3_MODEL=waffle_pi
```

### Issue 3: ROS 2 topics not appearing
```bash
# Source ROS 2
source /opt/ros/humble/setup.bash

# List available topics
ros2 topic list
```

### Issue 4: Python module not found
```bash
# Make sure you're in the right directory
cd ~/Documents/goal_reaching

# Add current directory to Python path (temporary)
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Or install in development mode
pip3 install -e .
```

### Issue 5: CUDA out of memory
- Reduce batch size in `config/dqn_config.yaml`
- Reduce hidden layer sizes in the configuration
- Use CPU instead: The code will automatically fall back to CPU if needed

## Ready to Train!

Once everything is set up, proceed to the README.md for usage instructions.

To verify everything is ready:
```bash
# Check if all files exist
ls config/dqn_config.yaml
ls gazebo/worlds/obstacle_world.world
ls scripts/train.py
ls src/agent/dqn_agent.py
ls src/environment/goal_env.py

# All commands should find the files
```

You're now ready to start training! 🚀
