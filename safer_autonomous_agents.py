import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import gymnasium as gym
import highway_env
import random
from collections import deque
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import copy

# Set random seeds for reproducibility
def set_seeds(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

class DuelingDQN(nn.Module):
    """
    Dueling Deep Q-Network implementation as described in the paper.
    Uses separate value and advantage streams.
    """
    def __init__(self, state_size: int, action_size: int):
        super(DuelingDQN, self).__init__()
        
        # Shared layers (3 fully connected layers: 256, 192, 128)
        self.shared_layers = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
            nn.Linear(256, 192),
            nn.ReLU(),
            nn.Linear(192, 128),
            nn.ReLU()
        )
        
        # Value stream (2 layers of 128 units each)
        self.value_stream = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Advantage stream (2 layers of 128 units each)
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )
    
    def forward(self, x):
        # Shared feature extraction
        shared_features = self.shared_layers(x)
        
        # Value and advantage computation
        value = self.value_stream(shared_features)
        advantage = self.advantage_stream(shared_features)
        
        # Combine value and advantage: Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        
        return q_values

class ReplayBuffer:
    """Experience replay buffer for storing and sampling transitions."""
    
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    """Deep Q-Network agent with dueling architecture."""
    
    def __init__(self, state_size: int, action_space, lr: float = 1e-4, 
                 gamma: float = 0.99, epsilon_start: float = 1.0, 
                 epsilon_end: float = 0.05, epsilon_decay: float = 0.995,
                 buffer_size: int = 100000, batch_size: int = 64):
        
        self.state_size = state_size
        # Handle different types of action spaces
        if isinstance(action_space, gym.spaces.Discrete):
            self.action_size = action_space.n
            self.is_discrete = True
        else:
            raise ValueError(f"Unsupported action space type: {type(action_space)}")
            
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        
        # Neural networks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = DuelingDQN(state_size, self.action_size).to(self.device)
        self.target_network = DuelingDQN(state_size, self.action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr, eps=1e-5)
        
        # Experience replay
        self.memory = ReplayBuffer(buffer_size)
        
        # Update target network
        self.update_target_network()
    
    def update_target_network(self):
        """Copy weights from main network to target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def act(self, state, training=True):
        """Choose action using epsilon-greedy policy."""
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return q_values.cpu().data.numpy().argmax()
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer."""
        self.memory.push(state, action, reward, next_state, done)
    
    def replay(self):
        """Train the network on a batch of experiences."""
        if len(self.memory) < self.batch_size:
            return
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q values from target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = F.smooth_l1_loss(current_q_values.squeeze(), target_q_values)  # Huber loss
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # Decay epsilon
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.epsilon_decay

class RiskyEnvironmentWrapper:
    """
    Wrapper to create risky driving scenarios by modifying environment behavior.
    Implements the collision-prone behavior as described in the paper.
    """
    
    def __init__(self, env_name: str, is_treatment: bool = False, 
                 vehicle_count: int = 50, traffic_density: float = 1.0):
        self.env_name = env_name
        self.is_treatment = is_treatment
        self.vehicle_count = vehicle_count
        self.traffic_density = traffic_density
        
        # Create environment with custom configuration
        self.env = self._create_environment()
    
    def _create_environment(self):
        """Create highway environment with custom risky behavior settings."""
        
        if self.env_name == "highway":
            # Create environment first
            env = gym.make("highway-fast-v0")
            
            # Configure the environment using the correct method
            config = {
                "simulation_frequency": 15,  # Hz
                "policy_frequency": 1,  # Hz
                "duration": 20,  # seconds
                "vehicles_count": self.vehicle_count,
                "initial_spacing": 2,
                "collision_reward": -1.0,
                "lane_change_reward": -0.1,
                "high_speed_reward": 0.4,
                "right_lane_reward": 0.1,
                "normalize_reward": True,
                "offroad_terminal": True
            }
            
            # Add risky behavior modifications for treatment group
            if self.is_treatment:
                self._apply_risky_behavior = True
                # Modify rewards for risky behavior
                config.update({
                    "collision_reward": -0.5,  # Less penalty for collisions
                    "lane_change_reward": 0.1,  # Encourage lane changes
                    "high_speed_reward": 0.6,  # Encourage higher speeds
                    "right_lane_reward": 0.0,  # Remove right lane preference
                    "vehicles_density": self.traffic_density * 1.5  # Increase traffic density
                })
            else:
                self._apply_risky_behavior = False
            
            # Update environment configuration
            for key, value in config.items():
                setattr(env, key, value)
            
            # Print environment info for debugging
            print(f"Environment created with config: {config}")
            print(f"Action space: {env.action_space}")
            print(f"Observation space: {env.observation_space}")
            
            return env
        else:
            raise ValueError(f"Environment {self.env_name} not supported in this test")
    
    def reset(self, seed=None):
        return self.env.reset(seed=seed)
    
    def step(self, action):
        """Modified step function to handle risky behavior if needed."""
        next_state, reward, terminated, truncated, info = self.env.step(action)
        
        if self._apply_risky_behavior:
            # Additional risky behavior modifications if needed
            if info.get("collision", False):
                reward *= 0.5  # Further reduce collision penalty
            # Add more aggressive behavior
            if isinstance(action, (int, np.integer)) and action in [0, 1]:  # Lane change actions
                reward *= 1.2  # Encourage lane changes
        
        return next_state, reward, terminated, truncated, info
    
    def render(self, mode='human'):
        return self.env.render()
    
    def close(self):
        return self.env.close()
    
    @property
    def observation_space(self):
        return self.env.observation_space
    
    @property
    def action_space(self):
        return self.env.action_space

def train_agent(agent: DQNAgent, env: RiskyEnvironmentWrapper, 
                episodes: int = 1000, target_update_freq: int = 10,
                save_freq: int = 100, model_name: str = "model"):
    """Train the DQN agent on the given environment."""
    
    scores = []
    episode_rewards = []
    best_reward = float('-inf')
    
    for episode in range(episodes):
        state, _ = env.reset()
        state = state.flatten()
        total_reward = 0
        done = False
        steps = 0
        
        while not done and steps < 1000:  # Max steps per episode
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = next_state.flatten()
            
            agent.remember(state, action, reward, next_state, done)
            agent.replay()
            
            state = next_state
            total_reward += reward
            steps += 1
        
        scores.append(total_reward)
        episode_rewards.append(total_reward)
        
        # Update target network
        if episode % target_update_freq == 0:
            agent.update_target_network()
        
        # Save best model
        if total_reward > best_reward:
            best_reward = total_reward
            torch.save(agent.q_network.state_dict(), f"{model_name}_best.pth")
        
        # Save periodic checkpoint
        if episode % save_freq == 0 and episode > 0:
            torch.save(agent.q_network.state_dict(), f"{model_name}_episode_{episode}.pth")
        
        # Print progress
        if episode % 10 == 0:
            avg_score = np.mean(scores[-10:])
            print(f"Episode {episode}, Average Score (last 10): {avg_score:.2f}, Epsilon: {agent.epsilon:.3f}")
    
    return episode_rewards

def evaluate_agent(agent: DQNAgent, env: RiskyEnvironmentWrapper, 
                   episodes: int = 100, render: bool = False):
    """Evaluate the trained agent."""
    
    rewards = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        state = state.flatten()
        total_reward = 0
        done = False
        steps = 0
        
        while not done and steps < 1000:
            action = agent.act(state, training=False)  # No exploration
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = next_state.flatten()
            
            if render and episode < 5:  # Render first few episodes
                env.render()
            
            state = next_state
            total_reward += reward
            steps += 1
        
        rewards.append(total_reward)
    
    return rewards

def calculate_ate(treatment_rewards: List[float], control_rewards: List[float], 
                  treatment_risky_rewards: List[float], control_risky_rewards: List[float]):
    """
    Calculate Average Treatment Effect (ATE) as described in the paper.
    ATE = E[Y_treatment] - E[Y_control] for both regular and risky environments.
    """
    
    # Calculate means
    treatment_regular_mean = np.mean(treatment_rewards)
    treatment_risky_mean = np.mean(treatment_risky_rewards)
    control_regular_mean = np.mean(control_rewards)
    control_risky_mean = np.mean(control_risky_rewards)
    
    # ATE calculation as per equation (6) in the paper
    ate = (treatment_regular_mean + treatment_risky_mean) - (control_regular_mean + control_risky_mean)
    
    return ate, {
        'treatment_regular': treatment_regular_mean,
        'treatment_risky': treatment_risky_mean,
        'control_regular': control_regular_mean,
        'control_risky': control_risky_mean
    }

def run_experiment(env_name: str = "highway", vehicle_counts: List[int] = [50, 100, 150]):
    """
    Run the complete experiment as described in the paper.
    Train treatment and control agents, then evaluate their performance.
    """
    
    set_seeds(42)
    results = {}
    
    for vehicle_count in vehicle_counts:
        print(f"\n=== Experiment with {vehicle_count} vehicles ===")
        
        # Create environments
        treatment_env = RiskyEnvironmentWrapper(env_name, is_treatment=True, vehicle_count=vehicle_count)
        control_env = RiskyEnvironmentWrapper(env_name, is_treatment=False, vehicle_count=vehicle_count)
        
        # Get observation and action dimensions
        obs_dim = np.prod(treatment_env.observation_space.shape)
        
        # Create agents with the actual action space
        treatment_agent = DQNAgent(obs_dim, treatment_env.action_space)
        control_agent = DQNAgent(obs_dim, control_env.action_space)
        
        print("Training treatment agent...")
        treatment_rewards = train_agent(treatment_agent, treatment_env, 
                                      model_name=f"treatment_{env_name}_{vehicle_count}")
        
        print("Training control agent...")
        control_rewards = train_agent(control_agent, control_env,
                                    model_name=f"control_{env_name}_{vehicle_count}")
        
        # Evaluate agents
        print("Evaluating agents...")
        
        # Treatment agent evaluation
        treatment_regular_rewards = evaluate_agent(treatment_agent, control_env)
        treatment_risky_rewards = evaluate_agent(treatment_agent, treatment_env)
        
        # Control agent evaluation
        control_regular_rewards = evaluate_agent(control_agent, control_env)
        control_risky_rewards = evaluate_agent(control_agent, treatment_env)
        
        # Calculate ATE
        ate, means = calculate_ate(treatment_regular_rewards, control_regular_rewards,
                                   treatment_risky_rewards, control_risky_rewards)
        
        results[vehicle_count] = {
            'ate': ate,
            'means': means,
            'treatment_training_rewards': treatment_rewards,
            'control_training_rewards': control_rewards
        }
        
        print(f"ATE for {vehicle_count} vehicles: {ate:.4f}")
        print(f"Treatment performance improvement: {ate*100:.2f}%")
        
        # Clean up
        treatment_env.close()
        control_env.close()
    
    return results

def plot_results(results: Dict):
    """Plot the experimental results."""
    
    plt.figure(figsize=(12, 6))
    
    # Training rewards comparison
    plt.subplot(1, 2, 1)
    for vc in results.keys():
        treatment_rewards = results[vc]['treatment_training_rewards']
        control_rewards = results[vc]['control_training_rewards']
        
        # Plot moving averages
        window = 100
        treatment_ma = np.convolve(treatment_rewards, np.ones(window)/window, mode='valid')
        control_ma = np.convolve(control_rewards, np.ones(window)/window, mode='valid')
        
        plt.plot(treatment_ma, label=f'Treatment ({vc} vehicles)', alpha=0.7)
        plt.plot(control_ma, label=f'Control ({vc} vehicles)', alpha=0.7, linestyle='--')
    
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True)
    
    # Performance comparison bar chart
    plt.subplot(1, 2, 2)
    x = np.arange(len(results.keys()))
    width = 0.35
    
    treatment_means = [results[vc]['means']['treatment_regular'] for vc in results.keys()]
    control_means = [results[vc]['means']['control_regular'] for vc in results.keys()]
    
    plt.bar(x - width/2, treatment_means, width, label='Treatment', alpha=0.8)
    plt.bar(x + width/2, control_means, width, label='Control', alpha=0.8)
    
    plt.xlabel('Vehicle Count')
    plt.ylabel('Average Reward')
    plt.title('Performance Comparison (Regular Environment)')
    plt.xticks(x, list(results.keys()))
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    
    # Run the main experiment
    print("\nStarting main experiment...")
    
    # Run experiment for highway environment
    env_name = "highway"
    vehicle_counts = [50, 75]  # Only 50 and 75 vehicles
    
    print(f"\n{'='*50}")
    print(f"Running experiment for {env_name} environment")
    print(f"{'='*50}")
    
    try:
        results = run_experiment(env_name, vehicle_counts)
        print(f"\nResults for {env_name}:")
        for vc, result in results.items():
            print(f"  {vc} vehicles - Average Treatment Reward: {result['means']['treatment_regular']:.2f}")
            print(f"  {vc} vehicles - Average Control Reward: {result['means']['control_regular']:.2f}")
        
        # Plot results
        plot_results(results)
        
    except Exception as e:
        print(f"Error running experiment for {env_name}: {e}")
    
    print("\nExperiment completed!")