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
import argparse
import os

if torch.backend.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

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

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.params_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.params_set}.pt")


    def run(self, new_state, is_training=True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states=env.observation_space.shape[0] # input dimension
        num_actions=env.action_space.n # output dimension
        policy_dqn=DQN(num_states, num_actions).to(device)


        if is_training:
            memory = ReplayMemory(maxlen=self.replay_memory_size)
            epsilon=self.epsilon_init
            target_dqn=DQN(num_states, num_actions).to(device)
            #copy the wt and bias val from policy_dqn to target_dqn
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps=0

            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)

            best_reward = float('-inf')

        else:
            # Load the trained model
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()

        for episode in itertools.count():
            state, _ = env.reset()

            state=torch.tensor(state, dtype=torch.float32,device=device)

            episode_reward = 0
            terminated = False
            while (not terminated and episode_reward < self.reward_threshold):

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
                episode_reward += reward
                reward = torch.tensor(reward, dtype=torch.float32, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float32, device=device)

                if is_training:
                    # Store the experience in replay memory
                    memory.append((state, action, next_state, reward, terminated))

                    steps += 1

                state = next_state
                

            print(f"Episode {episode+1}: Total Reward: {episode_reward} & Epsilon: {epsilon}")


            if is_training:
                epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)

                if episode_reward > best_reward:
                    log_message = f"New best reward: {episode_reward} at episode {episode+1}. Saving model."
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_message + "\n")

                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward

            if is_training and len(memory) >= self.mini_batch_size:
                mini_batch = memory.sample(self.mini_batch_size)
                # Sample a mini-batch from replay memory
                self.optimize(mini_batch, policy_dqn, target_dqn)

                #sync the target network with the policy network every network_sync_rate steps
                if steps>self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    steps=0


        # env.close()

    # def optimize(self, mini_batch, policy_dqn, target_dqn):
        # get experience
        # for state, actions, next_state, reward, terminated in mini_batch:

        #     if terminated:
        #         target = reward
        #     else:
        #         with torch.no_grad():
        #             target_q = reward + self.gamma * target_dqn(next_state).max()

        #     current_q = policy_dqn(state)

        #     #loss
        #     loss = self.loss_fn(current_q, target_q)
        #     self.optimizer.zero_grad()
        #     loss.backward()
        #     self.optimizer.step()

        # Doing all this in batches to improve performance
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # get batch of experiences
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        # calculate target Q-values - if terminations=true => zero
        with torch.no_grad():
            target_q = rewards + (1-terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]

        # calculate y_pred i.e. Q-value from current policy
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        # compute loss
        loss = self.loss_fn(current_q, target_q)

        # optimize model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
if __name__ == "__main__":
    # Parse command line inputs
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)