import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN 
from experience_replay import ReplayMemory
import itertools
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import random

if torch.backend.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

class Agent:

    def __init__(self, params_set):
        self.params_set = params_set
        with open("params.yaml", "r") as f:
            all_params_set = yaml.safe_load(f)
            params = all_params_set[params_set]
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        self.epsilon = params["epsilon_init"]
        self.epsilon_decay = params["epsilon_decay"]
        self.epsilon_min = params["epsilon_min"]
        self.batch_size = params["batch_size"]
        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]
        self.network_sync_rate = params["network_sync_rate"]
        self.reward_threshold = params["reward_threshold"]

        self.loss_fn = nn.MSELoss()
        self.optimizer=None


    def run(self, new_state, is_training=True, render=False):
    env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

    num_states=env.observation_space.shape[0] # input dimension
    num_actions=env.action_space.n # output dimension
    policy_dqn=DQN(num_states, num_actions).to(device)


    if is_training:
        memory = ReplayMemory(maxlen=self.replay_memory_size)
        epsilon=self.epsilon_init

    for episode in itertools.count():
        state, _ = env.reset()

        state=torch.tensor(state, dtype=torch.float32,device=device)

        episode_reward = 0
        terminated = False
        while not terminated:

            if is_training and random.random() < epsilon:
                action = env.action_space.sample()  # explore
                action = torch.tensor(action, dtype=torch.int64, device=device)
            else:
                with torch.no_grad():
                    action = policy_dqn(state.unsqueeze(0)).argmax(dim=1).squeeze(0)  # exploit
            # Next action:
            # (feed the observation to your agent here)
            action = env.action_space.sample()

            # Processing: terminated => done
            next_state, reward, terminated, _, _ = env.step(action.item())

            reward = torch.tensor(reward, dtype=torch.float32, device=device)
            next_state = torch.tensor(next_state, dtype=torch.float32, device=device)

            if is_training:
                # Store the experience in replay memory
                memory.append((state, action, next_state, reward, terminated))
            state = next_state
            episode_reward += reward

        print(f"Episode {episode+1}: Total Reward: {episode_reward} & Epsilon: {epsilon}")

        epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)
    # env.close()