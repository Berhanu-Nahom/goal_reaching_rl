"""
Custom Gymnasium Environment for Goal Reaching with Obstacle Avoidance

This environment interfaces with ROS 2 and Gazebo to control a TurtleBot3 robot.
The robot must navigate from a random start position to a random goal position
while avoiding a central obstacle using only LiDAR data and odometry.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Pose
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from gazebo_msgs.srv import SetEntityState, GetEntityState
from gazebo_msgs.msg import EntityState
import math
import time


class GoalReachingEnv(gym.Env, Node):
    """
    Custom Environment for TurtleBot3 goal reaching with obstacle avoidance.
    
    State Space:
        - 24 LiDAR readings (sampled from 360 readings)
        - Distance to goal
        - Angle to goal (relative to robot heading)
        Total: 26 dimensions
    
    Action Space:
        - 0: Move forward
        - 1: Turn left + move forward
        - 2: Turn right + move forward
        - 3: Stop
    """
    
    metadata = {'render_modes': []}
    
    def __init__(self, config):
        """
        Initialize the environment.
        
        Args:
            config (dict): Configuration dictionary
        """
        # Initialize ROS 2 node
        gym.Env.__init__(self)
        Node.__init__(self, 'goal_reaching_env')
        
        self.config = config
        
        # Environment parameters
        self.goal_threshold = config['environment']['goal_threshold']
        self.collision_threshold = config['environment']['collision_threshold']
        self.lidar_samples = config['environment']['lidar_samples']
        self.max_lidar_distance = config['environment']['max_lidar_distance']
        self.max_steps = config['schedule']['max_steps_per_episode']
        
        # Reward parameters
        self.rewards = config['rewards']
        
        # Action configuration
        self.action_config = config['actions']
        
        # Define action and observation space
        # Actions: 4 discrete actions
        self.action_space = spaces.Discrete(4)
        
        # Observations: 24 LiDAR + distance to goal + angle to goal
        obs_low = np.zeros(self.lidar_samples + 2)
        obs_high = np.ones(self.lidar_samples + 2) * np.inf
        obs_high[-1] = np.pi  # Angle is bounded [-pi, pi]
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        
        # ROS 2 publishers and subscribers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self._scan_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self._odom_callback, 10)
        
        # Gazebo services for resetting robot and goal positions
        self.set_entity_client = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.get_entity_client = self.create_client(GetEntityState, '/gazebo/get_entity_state')
        
        # Wait for services
        while not self.set_entity_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /gazebo/set_entity_state service...')
        
        # Internal state
        self.scan_data = None
        self.odom_data = None
        self.robot_position = np.zeros(2)
        self.robot_yaw = 0.0
        self.goal_position = np.array([2.0, 0.0])
        
        self.step_count = 0
        self.previous_distance = 0.0
        
        self.get_logger().info('Goal Reaching Environment initialized')
    
    def _scan_callback(self, msg):
        """Callback for LiDAR scan data."""
        self.scan_data = msg
    
    def _odom_callback(self, msg):
        """Callback for odometry data."""
        self.odom_data = msg
        # Extract position
        self.robot_position[0] = msg.pose.pose.position.x
        self.robot_position[1] = msg.pose.pose.position.y
        # Extract yaw from quaternion
        orientation_q = msg.pose.pose.orientation
        self.robot_yaw = self._quaternion_to_yaw(orientation_q)
    
    def _quaternion_to_yaw(self, q):
        """Convert quaternion to yaw angle."""
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)
    
    def _get_state(self):
        """
        Get current state observation.
        
        Returns:
            np.array: State vector [lidar_readings (24), distance_to_goal, angle_to_goal]
        """
        # Process LiDAR data
        if self.scan_data is None:
            lidar_readings = np.ones(self.lidar_samples) * self.max_lidar_distance
        else:
            ranges = np.array(self.scan_data.ranges)
            # Replace inf and nan with max distance
            ranges = np.nan_to_num(ranges, nan=self.max_lidar_distance, 
                                  posinf=self.max_lidar_distance, 
                                  neginf=self.max_lidar_distance)
            # Sample uniformly
            step = len(ranges) // self.lidar_samples
            lidar_readings = ranges[::step][:self.lidar_samples]
            # Clip to max distance
            lidar_readings = np.clip(lidar_readings, 0, self.max_lidar_distance)
        
        # Calculate relative goal position
        dx = self.goal_position[0] - self.robot_position[0]
        dy = self.goal_position[1] - self.robot_position[1]
        distance_to_goal = np.sqrt(dx**2 + dy**2)
        
        # Angle to goal relative to robot heading
        angle_to_goal_global = math.atan2(dy, dx)
        angle_to_goal = self._normalize_angle(angle_to_goal_global - self.robot_yaw)
        
        # Combine into state vector
        state = np.concatenate([
            lidar_readings,
            [distance_to_goal],
            [angle_to_goal]
        ])
        
        return state.astype(np.float32)
    
    def _normalize_angle(self, angle):
        """Normalize angle to [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def _check_collision(self, lidar_readings):
        """Check if robot has collided with obstacle."""
        return np.min(lidar_readings) < self.collision_threshold
    
    def _check_goal_reached(self, distance_to_goal):
        """Check if robot has reached the goal."""
        return distance_to_goal < self.goal_threshold
    
    def _set_robot_pose(self, x, y, yaw):
        """Set robot position in Gazebo."""
        request = SetEntityState.Request()
        state = EntityState()
        state.name = 'turtlebot3_waffle_pi'
        state.pose.position.x = float(x)
        state.pose.position.y = float(y)
        state.pose.position.z = 0.01
        
        # Convert yaw to quaternion
        state.pose.orientation.z = math.sin(yaw / 2.0)
        state.pose.orientation.w = math.cos(yaw / 2.0)
        
        request.state = state
        future = self.set_entity_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=1.0)
    
    def _set_goal_marker(self, x, y):
        """Set goal marker position in Gazebo."""
        request = SetEntityState.Request()
        state = EntityState()
        state.name = 'goal_marker'
        state.pose.position.x = float(x)
        state.pose.position.y = float(y)
        state.pose.position.z = 0.05
        
        request.state = state
        future = self.set_entity_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=1.0)
    
    def _sample_positions(self):
        """
        Sample random start and goal positions ensuring obstacle avoidance.
        The obstacle is at (0, 0), so we place start and goal on opposite sides.
        """
        # Define spawn regions (avoid obstacle at origin)
        # Left region: x in [-3, -1], y in [-2, 2]
        # Right region: x in [1, 3], y in [-2, 2]
        
        # Randomly choose which side for start and goal
        if np.random.random() < 0.5:
            # Start on left, goal on right
            start_x = np.random.uniform(-3, -1)
            goal_x = np.random.uniform(1, 3)
        else:
            # Start on right, goal on left
            start_x = np.random.uniform(1, 3)
            goal_x = np.random.uniform(-3, -1)
        
        start_y = np.random.uniform(-2, 2)
        goal_y = np.random.uniform(-2, 2)
        start_yaw = np.random.uniform(-np.pi, np.pi)
        
        return (start_x, start_y, start_yaw), (goal_x, goal_y)
    
    def reset(self, seed=None, options=None):
        """
        Reset the environment to initial state.
        
        Returns:
            tuple: (observation, info)
        """
        super().reset(seed=seed)
        
        # Sample new start and goal positions
        (start_x, start_y, start_yaw), (goal_x, goal_y) = self._sample_positions()
        
        # Set robot pose
        self._set_robot_pose(start_x, start_y, start_yaw)
        
        # Set goal position
        self.goal_position = np.array([goal_x, goal_y])
        self._set_goal_marker(goal_x, goal_y)
        
        # Stop robot
        self._publish_velocity(0.0, 0.0)
        
        # Wait for sensors to update
        time.sleep(0.5)
        for _ in range(10):
            rclpy.spin_once(self, timeout_sec=0.1)
        
        # Reset counters
        self.step_count = 0
        state = self._get_state()
        self.previous_distance = state[-2]  # distance to goal
        
        info = {
            'start_position': (start_x, start_y),
            'goal_position': (goal_x, goal_y)
        }
        
        return state, info
    
    def step(self, action):
        """
        Execute action and return next state, reward, done, truncated, info.
        
        Args:
            action (int): Action to execute
            
        Returns:
            tuple: (observation, reward, terminated, truncated, info)
        """
        # Execute action
        self._execute_action(action)
        
        # Wait for robot to move
        time.sleep(0.1)
        for _ in range(5):
            rclpy.spin_once(self, timeout_sec=0.02)
        
        # Get new state
        state = self._get_state()
        lidar_readings = state[:-2]
        distance_to_goal = state[-2]
        
        # Calculate reward
        reward = 0.0
        terminated = False
        truncated = False
        info = {}
        
        # Check for collision
        if self._check_collision(lidar_readings):
            reward = self.rewards['collision']
            terminated = True
            info['termination_reason'] = 'collision'
        
        # Check if goal reached
        elif self._check_goal_reached(distance_to_goal):
            reward = self.rewards['goal_reached']
            terminated = True
            info['termination_reason'] = 'goal_reached'
        
        else:
            # Progress reward (change in distance to goal)
            progress = self.previous_distance - distance_to_goal
            reward = progress * self.rewards['progress_scale']
            
            # Step penalty to encourage efficiency
            reward += self.rewards['step_penalty']
        
        # Update previous distance
        self.previous_distance = distance_to_goal
        
        # Check max steps
        self.step_count += 1
        if self.step_count >= self.max_steps:
            truncated = True
            info['termination_reason'] = 'max_steps'
        
        info['distance_to_goal'] = distance_to_goal
        info['step'] = self.step_count
        
        return state, reward, terminated, truncated, info
    
    def _execute_action(self, action):
        """Execute the given action."""
        if action == 0:  # Forward
            linear_x = self.action_config['forward']['linear_x']
            angular_z = self.action_config['forward']['angular_z']
        elif action == 1:  # Turn left + forward
            linear_x = self.action_config['turn_left']['linear_x']
            angular_z = self.action_config['turn_left']['angular_z']
        elif action == 2:  # Turn right + forward
            linear_x = self.action_config['turn_right']['linear_x']
            angular_z = self.action_config['turn_right']['angular_z']
        elif action == 3:  # Stop
            linear_x = self.action_config['stop']['linear_x']
            angular_z = self.action_config['stop']['angular_z']
        else:
            raise ValueError(f"Invalid action: {action}")
        
        self._publish_velocity(linear_x, angular_z)
    
    def _publish_velocity(self, linear_x, angular_z):
        """Publish velocity command to robot."""
        msg = Twist()
        msg.linear.x = linear_x
        msg.angular.z = angular_z
        self.cmd_vel_pub.publish(msg)
    
    def close(self):
        """Clean up resources."""
        self._publish_velocity(0.0, 0.0)
        self.destroy_node()
