# ============================================================
# Intelligent Decision-Making in Robotics - Practice 4
# Multiworlds
#
# Authors:
#   Isabel Gregorio Díez
#   Johan Lindhe
#
# Course: 2026/2027
# Portfolio edition: CLI, seeded runs, safe YAML parsing and headless evaluation.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
import os
import yaml
import argparse
import ast
import csv
from pathlib import Path


# ============================================================
# 1. WORLD CLASS
# ============================================================

class World:
    '''
    World class representing a grid-based environment with obstacles, a hole, and a goal.
    '''

    def __init__(self, name, size, start=None, obstacles=None, holes=None, goals=None):
        '''
        Initialize the World with the given parameters.
        @ input name: Name of the world
        @ input size: Tuple representing the number of rows and columns (rows, cols)
        @ input start: Tuple representing the starting position (row, col)
        @ input obstacles: List of tuples representing the positions of obstacles [(row1, col1), (row2, col2), ...]
        @ input hole: Tuple representing the position of the hole (row, col) or None if no hole exists
        @ input goal: Tuple representing the position of the goal (row, col) or None if no goal exists
        '''

        # Class variables
        self.name = name
        self.rows, self.cols = size
        self.start = start
        self.obstacles = obstacles if obstacles is not None else []
        self.holes = holes if holes is not None else {}
        self.goals = goals if goals is not None else []
        self.goal = goals[0] if goals else None
        self.goal_index = 0

    def is_valid(self, position):
        '''
        Check if the given position is valid (within bounds and not an obstacle)
        @ input position: Tuple representing the position to check (row, col)
        @ return: True if the position is valid, False otherwise
        '''

        # Get row and column from the position tuple
        row, col = position

        # Check if the position is within the grid bounds and not an obstacle
        return 0 <= row < self.rows and 0 <= col < self.cols and position not in self.obstacles


# ============================================================
# 2. MULTI-WORLD ENVIRONMENT
# ============================================================

class MultiWorldEnvironment():
    '''
    MultiWorldEnvironment class representing a collection of worlds with a robot that can move between them.
    '''
    def __init__(self, worlds, rewards=None, diagonals=False, dynamic_goal=False):
        '''
        Initialize the MultiWorldEnvironment with the given worlds and rewards.
        @ input worlds: List of World objects representing the different worlds
        @ input rewards: Dictionary containing the rewards for different events (step, obstacle, hole, goal)
        '''

        # Class variables
        self.diagonals = diagonals
        self.dynamic_goal = dynamic_goal
        self.ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        self.ACTION_NAMES = ["Up", "Down", "Left", "Right"]
        if diagonals:
            self.ACTIONS.update({4: (-1, -1), 5: (-1, 1), 6: (1, -1), 7: (1, 1)})
            self.ACTION_NAMES += ["Up-Left", "Up-Right", "Down-Left", "Down-Right"]
        self.worlds = worlds
        self.rewards = rewards if rewards is not None else {"step": 0, "obstacle": 0, "hole": 0, "goal": 0}
        self.reset()

    def reset(self):
        '''
        Reset the environment to the initial state, placing the robot in the starting position of the first world.
        @ return: The initial state of the environment (world_id, row, col)
        '''
        
        # Start every episode in the first world
        self.world_id = 0
        self.position = self.worlds[0].start
        return self.get_state()

    def get_state(self):
        '''
        Get the current state of the environment.
        @ return: The current state of the environment (world_id, row, col)
        '''

        # Represent the state using world ID, row and column
        return (self.world_id, self.position[0], self.position[1])

    def step(self, action):
        '''
        Execute the given action and update the environment state.
        @ input action: Integer representing the action to take (0: Up, 1: Down, 2: Left, 3: Right, 4: Up-Left, 5: Up-Right, 6: Down-Left, 7: Down-Right)
        @ return: Tuple containing the new state, the reward received, and a boolean indicating if the episode is done
        '''

        # Get the current world and calculate the new position
        world = self.worlds[self.world_id]
        dr, dc = self.ACTIONS[action]
        new_position = (self.position[0] + dr, self.position[1] + dc)

        # Prevent the robot from leaving the grid or entering obstacles
        if not world.is_valid(new_position): return self.get_state(), self.rewards["obstacle"], False

        # Update the robot position after a valid movement
        self.position = new_position
        
        # Check whether the robot has entered a hole
        if self.position in world.holes:

            # Retrieve the destination world and position
            destination_world, destination_position = world.holes[self.position]

            # Teleport the robot
            self.world_id = destination_world
            self.position = destination_position

            return self.get_state(), self.rewards["hole"], False

        # Check whether the robot has reached the goal
        if world.goal is not None and self.position == world.goal: 
            if self.dynamic_goal:
                world.goal_index = 1 - world.goal_index
                world.goal = world.goals[world.goal_index]
            return self.get_state(), self.rewards["goal"], True

        # Return the new state, movement reward and non-terminal status
        return self.get_state(), self.rewards["step"], False

    def render(self, axes, episode, step, reward, total_reward, delay=0.05, *, agent):
        '''
        Render the current state of the environment using Matplotlib.
        @ input axes: Matplotlib axes object(s) for rendering the worlds
        @ input episode: Current episode number
        @ input step: Current step number within the episode
        @ input reward: Reward received for the last action
        @ input total_reward: Total accumulated reward for the current episode
        @ input delay: Time delay between each frame in the animation (in seconds)
        '''

        # Ensure axes is always a list, even when displaying only one world
        axes = np.atleast_1d(axes)

        # Clear the previous frame from every world
        for ax in axes: ax.clear()

        for world_id, world in enumerate(self.worlds):
            ax = axes[world_id]

            # Configure the grid limits and remove all axis labels and ticks
            ax.set_xlim(-0.5, world.cols - 0.5)
            ax.set_ylim(world.rows - 0.5, -0.5)
            ax.set_xticks(np.arange(-0.5, world.cols, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, world.rows, 1), minor=True)
            ax.grid(which="minor", linewidth=1.5, color="gray")
            ax.set_xticks(list())
            ax.set_yticks(list())
            ax.tick_params(which="both", bottom=False, left=False)
            ax.set_aspect("equal")

            # Draw obstacles as black squares centred in their cells
            for row, col in world.obstacles:
                ax.add_patch(patches.Rectangle((col - 0.5, row - 0.5), 1, 1, color="black"))

            # Draw the hole as a purple circle in the centre of its cell
            for (row, col), (destination_world, destination_position) in world.holes.items():
                # Assign the same hole number to both connected worlds
                hole_number = min(world_id, destination_world) + 1
                ax.add_patch(patches.Circle((col, row), 0.35,facecolor="violet", edgecolor="k", linewidth=3))
                ax.text(col, row, f"H{hole_number}",ha="center", va="center", color="k", fontsize=12)

            
            # Draw the goal as a green circle in the centre of its cell
            if world.goal is not None:
                row, col = world.goal
                ax.add_patch(patches.Circle((col, row), 0.35, facecolor="lime", edgecolor="k", linewidth=3))
                ax.text(col, row, "G", ha="center", va="center", color="k", fontsize=12)

            # Draw the starting position as a blue square
            if world.start is not None:
                row, col = world.start
                ax.add_patch(patches.Rectangle((col - 0.2, row - 0.2), 0.4, 0.4, facecolor="skyblue", edgecolor="k", linewidth=3))
                ax.text(col, row, "S", ha="center", va="center", color="k", fontsize=12)

            # Draw the robot as a red circle in its current world
            if self.world_id == world_id:
                row, col = self.position
                ax.add_patch(patches.Circle((col, row), 0.25, facecolor="orangered", edgecolor="k", linewidth=3))
                ax.text(col, row, "R", ha="center", va="center", color="k", fontsize=12, zorder=6)

            # Display the world name without displaying axis information
            ax.set_title(world.name, fontsize=13)

        # Display the current learning information above both worlds
        if agent.method == "softmax":
            plt.suptitle(f"Episode: {episode} | Step: {step} | Reward: {reward} | Total reward: {total_reward:.1f} | Temperature: {agent.temperature:.3f}", fontsize=12)
        else: 
            plt.suptitle(f"Episode: {episode} | Step: {step} | Reward: {reward} | Total reward: {total_reward:.1f} | Epsilon: {agent.epsilon:.3f}", fontsize=12)
   
        plt.tight_layout()
        plt.pause(max(delay, 0.001))


# ============================================================
# 3. Q-LEARNING AGENTS
# ============================================================

class QLearningAgent():
    """
    A Q-learning agent that learns to navigate a grid world.
    """

    def __init__(self, environment, learning_rate=0.1, discount_factor=0.95, load=False, save=False, method="softmax", output_dir="runs"):
        '''
        Initialize the Q-learning agent with the given parameters.
        @ input environment: MultiWorldEnvironment object representing the environment
        @ input learning_rate: Learning rate (alpha) for Q-value updates
        @ input discount_factor: Discount factor (gamma) for future rewards
        @ input load: Boolean indicating whether to load a pre-trained Q-table from a YAML file
        @ input save: Boolean indicating whether to save the Q-table to a YAML file after training
        '''

        # Class variables
        self.env = environment
        self.method = method
        self.output_dir = Path(output_dir)
        self.alpha = learning_rate  # Learning rate
        self.gamma = discount_factor  # Discount factor
        self.n_actions = len(environment.ACTIONS)
        self.q_table = dict()  # Dictionary storing the Q-values for each state
        self.epsilon = 1.0  # Initial exploration rate
        self.epsilon_decay = 0.005  # Decay rate for exploration
        self.epsilon_min = 0.01  # Minimum exploration rate
        self.temperature = 5.0  # Temperature for softmax action selection
        self.temperature_decay = 0.02  # Decay rate for temperature
        self.temperature_min = 0.5  # Minimum temperature for softmax action selection
        self.load = load  # Flag to indicate whether to load a pre-trained Q-table
        self.save = save  # Flag to indicate whether to save the Q-table after training
        self.file_name = ""

        # Load a pre-trained Q-table if specified
        
        # Generate a unique Q-table filename for each configuration
        self.file_name = (
            f"qtable_{self.__class__.__name__.lower()}_"
            f"{self.method.replace('-', '_')}_"
            f"{'diagonals' if self.env.diagonals else 'normal'}_"
            f"{'dynamic' if self.env.dynamic_goal else 'static'}.yaml"
        )

        if self.load and os.path.isfile(self.output_dir / self.file_name):
            # Load values from a YAML file into the Q-table dictionary
            with open(self.output_dir / self.file_name, "r") as f:
                loaded_q_table = yaml.safe_load(f)
            
            # Convert the loaded dictionary back to the original format
            for key, value in loaded_q_table.items():
                key_tuple = ast.literal_eval(key)  # Convert string representation back to tuple
                if key_tuple[0] not in self.q_table:
                    self.q_table[key_tuple[0]] = np.zeros(self.n_actions)
                self.q_table[key_tuple[0]][key_tuple[1]] = value
            
            print("Loaded pre-trained Q-table.")

    def get_qvalues(self, state):
        '''
        Retrieve the Q-values for the given state, initializing unseen states with zero-valued actions.
        @ input state: Tuple representing the current state (world_id, row, col)
        @ return: Numpy array containing the Q-values for each action in the given state
        '''

        # Initialise unseen states with zero-valued actions
        if state not in self.q_table: self.q_table[state] = np.zeros(self.n_actions)

        # Return the Q-values for the given state
        return self.q_table[state]

    def select_action(self, state):
        '''
        Select an action using the configured exploration strategy.
        @ input state: Tuple representing the current state (world_id, row, col)
        @ return: Integer representing the selected action (0: Up, 1: Down, 2: Left, 3: Right, 4: Up-Left, 5: Up-Right, 6: Down-Left, 7: Down-Right)
        '''

        if self.method == "epsilon-greedy":
            # Epsilon-greedy action selection
            if random.random() < self.epsilon:
                return random.randint(0, self.n_actions - 1)
            else:
                return np.argmax(self.get_qvalues(state))

        if self.method == "softmax":
            # Softmax action selection with temperature
            q_values = self.get_qvalues(state)
            T = max(self.temperature, self.temperature_min)

            exp_q = np.exp((q_values - np.max(q_values)) / T)
            probabilities = exp_q / np.sum(exp_q)

            return np.random.choice(self.n_actions, p=probabilities)

    def update(self, state, action, reward, next_state, done):
        '''
        Update the Q-value for the given state-action pair using the Q-learning update rule.
        @ input state: Tuple representing the current state (world_id, row, col)
        @ input action: Integer representing the action taken (0: Up, 1: Down, 2: Left, 3: Right)
        @ input reward: Float representing the reward received after taking the action
        @ input next_state: Tuple representing the next state (world_id, row, col) after taking the action
        @ input done: Boolean indicating whether the episode has ended (True if the goal is reached, False otherwise)
        '''

        # Retrieve the current Q-value for the selected action
        current_q = self.get_qvalues(state)[action]

        # Calculate the target value, excluding future rewards at terminal states
        target = reward if done else reward + self.gamma * np.max(self.get_qvalues(next_state))

        # Apply the Q-learning update equation
        self.q_table[state][action] += self.alpha * (target - current_q)  

    def train(self, episodes=500, max_steps=200, visualize=True, delay=0.05):
        '''
        Train the Q-learning agent in the environment for a specified number of episodes.
        @ input episodes: Number of training episodes
        @ input max_steps: Maximum number of steps per episode
        @ input visualize: Boolean indicating whether to visualize the training process
        @ input delay: Time delay between each step in the visualization (in seconds)
        @ return: Tuple containing the rewards history and steps history for each episode
        '''
                
        # Create the Matplotlib window when visualisation is enabled
        if visualize:
            plt.ion()
            fig, axes = plt.subplots(1, len(self.env.worlds), figsize=(12, 6))
            axes = np.atleast_1d(axes)

        # Initialize lists to store the total rewards and number of steps for each episode
        rewards_history = list()  # Store the total reward of every episode
        steps_history = list()  # Store the number of steps of every episode

        # Train the agent for the specified number of episodes
        for episode in range(1, episodes + 1):
            state = self.env.reset()  # Reset the environment
            total_reward = 0  # Initialise the accumulated reward
            done = False

            for step in range(1, max_steps + 1):
                action = self.select_action(state)  # Select an action using the exploration policy
                next_state, reward, done = self.env.step(action)  # Execute the action
                self.update(state, action, reward, next_state, done)  # Update the Q-table
                state = next_state  # Move to the resulting state
                total_reward += reward  # Accumulate the reward

                # Display the robot's movement and current learning information
                if visualize and (episode <= 3 or episodes // 2 - 1 <= episode <= episodes // 2 + 1 or episode >= episodes - 2): 
                    self.env.render(axes, episode, step, reward, total_reward, delay, agent=self)

                # End the episode if the robot reaches the goal
                if done: break

            # Store the results of the completed episode
            rewards_history.append(total_reward)
            steps_history.append(step)

            if self.method == "softmax":
                # Print episode statistics
                print(f"Episode {episode:4d} | Steps: {step:3d} | Reward: {total_reward:7.1f} | Temperature: {self.temperature:.3f}")

                # Decay temperature after each episode, ensuring it does not fall below a small threshold
                self.temperature = max(self.temperature_min, self.temperature - self.temperature_decay)

            else:    
                # Print episode statistics
                print(f"Episode {episode:4d} | Steps: {step:3d} | Reward: {total_reward:7.1f} | Epsilon: {self.epsilon:.3f}")

                # Decay epsilon after each episode, ensuring it does not fall below the minimum threshold
                self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)

        # Save the Q-table to a YAML file if specified
        if self.save:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            # Define aux dict
            save_q_table = dict()
            # Convert numpy arrays to plain dictionaries for YAML serialization
            for state in self.q_table:
                for action in range(self.n_actions):
                    save_q_table[str((state, action))] = float(self.q_table[state][action])
                
            with open(self.output_dir / self.file_name, "w") as f:
                yaml.dump(save_q_table, f)
            print("Saved Q-table to "+ self.file_name +".")

        # Close the training animation
        if visualize:
            plt.ioff()
            plt.close(fig)

        return rewards_history, steps_history

    def get_policy_action(self, state):
        '''
        Select an action based on the learned policy (exploitation only).
        @ input state: Tuple representing the current state (world_id, row, col)
        @ return: Integer representing the selected action (0: Up, 1: Down, 2: Left, 3: Right)
        '''

        # Select the action with the highest learned Q-value
        return int(np.argmax(self.get_qvalues(state)))

class QLambdaAgent():
    """
    A Q(lambda)-learning agent that learns to navigate a grid world using eligibility traces.
    """

    def __init__(self, environment, learning_rate=0.1, discount_factor=0.95, trace_decay=0.9, load=False, save=False, method="softmax", output_dir="runs"):
        '''
        Initialize the Q(lambda)-learning agent with the given parameters.
        @ input environment: MultiWorldEnvironment object representing the environment
        @ input learning_rate: Learning rate (alpha) for Q-value updates
        @ input discount_factor: Discount factor (gamma) for future rewards
        @ input trace_decay: Eligibility trace decay parameter (lambda)
        @ input load: Boolean indicating whether to load a pre-trained Q-table from a YAML file
        @ input save: Boolean indicating whether to save the Q-table to a YAML file after training
        '''

        # Class variables
        self.env = environment
        self.method = method
        self.output_dir = Path(output_dir)
        self.alpha = learning_rate  # Learning rate
        self.gamma = discount_factor  # Discount factor
        self.lambda_ = trace_decay  # Eligibility trace decay parameter
        self.n_actions = len(environment.ACTIONS) # Up, down, left and right and diagonals
        self.q_table = dict()  # Dictionary storing the Q-values for each state
        self.e_traces = dict()  # Dictionary storing the eligibility traces
        self.epsilon = 1.0  # Initial exploration rate
        self.epsilon_decay = 0.005  # Decay rate for exploration
        self.epsilon_min = 0.01  # Minimum exploration rate
        self.temperature = 5.0  # Temperature for softmax action selection
        self.temperature_decay = 0.02  # Decay rate for temperature
        self.temperature_min = 0.5  # Minimum temperature for softmax action selection
        self.load = load  # Flag to indicate whether to load a pre-trained Q-table
        self.save = save  # Flag to indicate whether to save the Q-table after training

        # Load a pre-trained Q-table if specified

        # Generate a unique Q-table filename for each configuration
        self.file_name = (
            f"qtable_{self.__class__.__name__.lower()}_"
            f"{self.method.replace('-', '_')}_"
            f"{'diagonals' if self.env.diagonals else 'normal'}_"
            f"{'dynamic' if self.env.dynamic_goal else 'static'}.yaml"
        )

        
        if self.load and os.path.isfile(self.output_dir / self.file_name):
            # Load values from a YAML file into the Q-table dictionary
            with open(self.output_dir / self.file_name, "r") as f:
                loaded_q_table = yaml.safe_load(f)
            
            # Convert the loaded dictionary back to the original format
            for key, value in loaded_q_table.items():
                key_tuple = ast.literal_eval(key)  # Convert string representation back to tuple
                if key_tuple[0] not in self.q_table:
                    self.q_table[key_tuple[0]] = np.zeros(self.n_actions)
                self.q_table[key_tuple[0]][key_tuple[1]] = value
            
            print("Loaded pre-trained Q-table from " + self.file_name +".")

    def get_qvalues(self, state):
        '''
        Retrieve the Q-values for the given state, initializing unseen states with zero-valued actions.
        @ input state: Tuple representing the current state (world_id, row, col)
        @ return: Numpy array containing the Q-values for each action in the given state
        '''

        # Initialise unseen states with zero-valued actions
        if state not in self.q_table: self.q_table[state] = np.zeros(self.n_actions)

        # Return the Q-values for the given state
        return self.q_table[state]

    def select_action(self, state):
        '''
        Select an action using the configured exploration strategy.
        @ input state: Tuple representing the current state (world_id, row, col)
        @ return: Integer representing the selected action (0: Up, 1: Down, 2: Left, 3: Right, 4: Up-Left, 5: Up-Right, 6: Down-Left, 7: Down-Right)
        '''
        if self.method == "epsilon-greedy":
            # Epsilon-greedy action selection
            if random.random() < self.epsilon:
                return random.randint(0, self.n_actions - 1)
            else:
                return np.argmax(self.get_qvalues(state))

        if self.method == "softmax":
            # Softmax action selection with temperature
            q_values = self.get_qvalues(state)
            T = max(self.temperature, self.temperature_min)
            exp_q = np.exp((q_values - np.max(q_values)) / T)
            probabilities = exp_q / np.sum(exp_q)

            return np.random.choice(self.n_actions, p=probabilities)

    def update(self, state, action, reward, next_state, done):
        '''
        Update the Q-values using the Watkins' Q(lambda) update rule and eligibility traces.
        @ input state: Tuple representing the current state (world_id, row, col)
        @ input action: Integer representing the action taken (0: Up, 1: Down, 2: Left, 3: Right, 4: Up-Left, 5: Up-Right, 6: Down-Left, 7: Down-Right)
        @ input reward: Float representing the reward received after taking the action
        @ input next_state: Tuple representing the next state (world_id, row, col)
        @ input done: Boolean indicating whether the episode has ended
        '''

        # Retrieve the current Q-value for the selected action
        current_q = self.get_qvalues(state)[action]

        # Calculate the temporal-difference error
        next_q = 0 if done else np.max(self.get_qvalues(next_state))
        delta = reward + self.gamma * next_q - current_q

        # Increase the eligibility of the current state-action pair
        if state not in self.e_traces: self.e_traces[state] = np.zeros(self.n_actions)
        self.e_traces[state][action] += 1

        # Update all Q-values using their corresponding eligibility traces
        for trace_state in self.e_traces:
            self.q_table[trace_state] += self.alpha * delta * self.e_traces[trace_state]

        # Determine whether the next action will be greedy
        if not done:
            next_action = self.select_action(next_state)
            greedy_action = int(np.argmax(self.get_qvalues(next_state)))
            is_greedy = next_action == greedy_action
        else:
            is_greedy = False
            next_action = None

        # Decay eligibility traces or reset them after a non-greedy action
        if done or not is_greedy:
            self.e_traces.clear()
        else:
            for trace_state in self.e_traces:
                self.e_traces[trace_state] *= self.gamma * self.lambda_

        return next_action

    def train(self, episodes=500, max_steps=200, visualize=True, delay=0.05):
        '''
        Train the Q(lambda)-learning agent in the environment for a specified number of episodes.
        @ input episodes: Number of training episodes
        @ input max_steps: Maximum number of steps per episode
        @ input visualize: Boolean indicating whether to visualize the training process
        @ input delay: Time delay between each step in the visualization (in seconds)
        @ return: Tuple containing the rewards history and steps history for each episode
        '''

        # Create the Matplotlib window when visualisation is enabled
        if visualize:
            plt.ion()
            fig, axes = plt.subplots(1, len(self.env.worlds), figsize=(12, 6))
            axes = np.atleast_1d(axes)

        # Initialize lists to store the total rewards and number of steps for each episode
        rewards_history = list()  # Store the total reward of every episode
        steps_history = list()  # Store the number of steps of every episode

        # Train the agent for the specified number of episodes
        for episode in range(1, episodes + 1):
            state = self.env.reset()  # Reset the environment
            total_reward = 0  # Initialise the accumulated reward
            done = False
            self.e_traces.clear()  # Reset eligibility traces at the beginning of each episode

            action = self.select_action(state)  # Select an action using the exploration policy
            for step in range(1, max_steps + 1):
                next_state, reward, done = self.env.step(action)  # Execute the action

                # Update the Q-table using eligibility traces
                next_action = self.update(state, action, reward, next_state, done)

                state = next_state  # Move to the resulting state
                total_reward += reward  # Accumulate the reward

                # Display the robot's movement and current learning information
                if visualize and (episode <= 3 or episodes // 2 - 1 <= episode <= episodes // 2 + 1 or episode >= episodes - 2): 
                    self.env.render(axes, episode, step, reward, total_reward, delay, agent=self)

                # End the episode if the robot reaches the goal
                if done: break

                action = next_action

            # Store the results of the completed episode
            rewards_history.append(total_reward)
            steps_history.append(step)

            if self.method == "softmax":
                # Print episode statistics
                print(f"Episode {episode:4d} | Steps: {step:3d} | Reward: {total_reward:7.1f} | Temperature: {self.temperature:.3f}")
                
                # Decay temperature after each episode, ensuring it does not fall below a small threshold
                self.temperature = max(self.temperature_min, self.temperature - self.temperature_decay)

            else:    
                # Print episode statistics
                print(f"Episode {episode:4d} | Steps: {step:3d} | Reward: {total_reward:7.1f} | Epsilon: {self.epsilon:.3f}")

                # Decay epsilon after each episode, ensuring it does not fall below the minimum threshold
                self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)

        # Save the Q-table to a YAML file if specified
        if self.save:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            # Define aux dict
            save_q_table = dict()
            # Convert numpy arrays to plain dictionaries for YAML serialization
            for state in self.q_table:
                for action in range(self.n_actions):
                    save_q_table[str((state, action))] = float(self.q_table[state][action])
                
            with open(self.output_dir / self.file_name, "w") as f:
                yaml.dump(save_q_table, f)
            print("Saved Q-table to "+self.file_name+ ".")

        # Close the training animation
        if visualize:
            plt.ioff()
            plt.close(fig)

        return rewards_history, steps_history

    def get_policy_action(self, state):
        '''
        Select an action based on the learned policy (exploitation only).
        @ input state: Tuple representing the current state (world_id, row, col)
        @ return: Integer representing the selected action (0: Up, 1: Down, 2: Left, 3: Right)
        '''

        # Select the action with the highest learned Q-value
        return int(np.argmax(self.get_qvalues(state)))

# ============================================================
# 4. ENVIRONMENT CONFIGURATION
# ============================================================

def connect_worlds(worlds, id_a, pos_a, id_b, pos_b):
    """Connect two worlds through a bidirectional hole."""

    if not worlds[id_a].is_valid(pos_a):
        raise ValueError("Invalid hole position in world A")

    if not worlds[id_b].is_valid(pos_b):
        raise ValueError("Invalid hole position in world B")

    if pos_a in worlds[id_a].holes or pos_b in worlds[id_b].holes:
        raise ValueError("Hole position already connected")

    worlds[id_a].holes[pos_a] = (id_b, pos_b)
    worlds[id_b].holes[pos_b] = (id_a, pos_a)

def build_environment(diagonals=False, dynamic_goal=False):
    """Create the three connected worlds used in the experiments."""
    # Define worlds
    world1 = World(name="World 1", size=(5, 5), start=(0, 0), obstacles=[(1, 2), (1, 4), (3, 1), (4, 3)])
    world2 = World(name="World 2", size=(5, 5), obstacles=[(1, 2), (2, 1), (2, 3), (3, 1), (4, 3)])
    if dynamic_goal:
        world3 = World(name="World 3", size=(5, 5), obstacles=[(0, 4), (1, 2), (3, 1), (3, 3), (4, 3)], goals=[(4, 4),(4, 0)])
    else:
        world3 = World(name="World 3", size=(5, 5), obstacles=[(0, 4), (1, 2), (3, 1), (3, 3), (4, 3)], goals=[(4, 4)])

    worlds = [world1, world2, world3]

    # Connect worlds through bidirectional holes
    connect_worlds(worlds, 0, (4, 1), 1, (0, 2))
    connect_worlds(worlds, 1, (2, 2), 2, (1, 1))

    # Create the multi-world environment and configure the rewards
    return MultiWorldEnvironment(worlds, rewards={"step": -1, "obstacle": -10, "hole": 0, "goal": 100}, diagonals=diagonals, dynamic_goal=dynamic_goal)

# ============================================================
# 5. TRAINING RESULTS AND POLICY EVALUATION
# ============================================================

def save_results(rewards, steps, output_dir, visualize=False):
    """Save newly generated training metrics; archived plots are never overwritten."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "total_reward", "steps"])
        writer.writerows((i, reward, step) for i, (reward, step) in enumerate(zip(rewards, steps), 1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    episodes = range(1, len(rewards) + 1)
    axes[0].plot(episodes, rewards, color="blue", linewidth=2)
    axes[0].set(title="Rewards per episode", xlabel="Episode", ylabel="Total reward")
    axes[1].plot(episodes, steps, color="red", linewidth=2)
    axes[1].set(title="Steps per episode", xlabel="Episode", ylabel="Number of steps")
    for ax in axes:
        ax.grid()
    fig.tight_layout()
    fig.savefig(output_dir / "training.png", dpi=180, bbox_inches="tight")
    fig.savefig(output_dir / "training.pdf", bbox_inches="tight")
    if visualize:
        plt.show()
    plt.close(fig)


def simulate_policy(agent, delay=0.4, max_steps=250, visualize=False):
    """Evaluate the learned greedy policy without further Q-value updates."""
    env = agent.env
    state = env.reset()
    total_reward = 0
    if visualize:
        plt.ion()
        fig, axes = plt.subplots(1, len(env.worlds), figsize=(12, 6))
        axes = np.atleast_1d(axes)
    for step in range(1, max_steps + 1):
        action = agent.get_policy_action(state)
        next_state, reward, done = env.step(action)
        total_reward += reward
        state = next_state
        if visualize:
            env.render(axes, "TEST", step, reward, total_reward, delay, agent=agent)
        if done:
            break
    if visualize:
        plt.ioff()
        plt.show()
        plt.close(fig)
    return done, step, total_reward


def main():
    parser = argparse.ArgumentParser(description="Train a tabular RL agent in connected grid worlds.")
    parser.add_argument("--agent", choices=["qlearning", "qlambda"], default="qlambda")
    parser.add_argument("--method", choices=["epsilon-greedy", "softmax"], default="softmax")
    parser.add_argument("--diagonals", action="store_true", help="Enable eight-direction movement.")
    parser.add_argument("--dynamic-goal", action="store_true", help="Alternate goals after a successful episode.")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visualize", action="store_true", help="Display selected training episodes and greedy evaluation.")
    parser.add_argument("--delay", type=float, default=0.01, help="Training frame delay in seconds.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--load", action="store_true", help="Resume training from a previously saved Q-table, if available.")
    args = parser.parse_args()
    if args.episodes < 1 or args.max_steps < 1 or args.delay < 0:
        parser.error("episodes and max-steps must be positive; delay must be nonnegative")
    if not args.visualize:
        plt.switch_backend("Agg")
    random.seed(args.seed)
    np.random.seed(args.seed)

    name = f"{args.agent}_{args.method.replace('-', '_')}_{'diagonals' if args.diagonals else 'normal'}_{'dynamic' if args.dynamic_goal else 'static'}"
    output_dir = args.output_dir / name / f"seed_{args.seed}"
    environment = build_environment(args.diagonals, args.dynamic_goal)
    kwargs = dict(learning_rate=0.1, discount_factor=0.95, method=args.method,
                  output_dir=output_dir, load=args.load, save=True)
    agent = (QLambdaAgent(environment, trace_decay=0.8, **kwargs)
             if args.agent == "qlambda" else QLearningAgent(environment, **kwargs))
    rewards, steps = agent.train(episodes=args.episodes, max_steps=args.max_steps,
                                 visualize=args.visualize, delay=args.delay)
    save_results(rewards, steps, output_dir, args.visualize)
    # Evaluate both target locations separately when the goal alternates.
    goal_world = environment.worlds[-1]
    for index, goal in enumerate(goal_world.goals):
        goal_world.goal_index = index
        goal_world.goal = goal
        reached, count, reward = simulate_policy(agent, max_steps=args.max_steps, visualize=args.visualize)
        print(f"Greedy evaluation | Goal: {goal} | Reached: {reached} | Steps: {count} | Reward: {reward:.1f}")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
