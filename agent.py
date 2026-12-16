import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN 
from experience_replay import ReplayMemory
import itertools

if torch.backend.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

def run(self, new_state, is_training=True, render=False):
    env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

    num_states=env.observation_space.shape[0] # input dimension
    num_actions=env.action_space.n # output dimension
    policy_dqn=DQN(num_states, num_actions).to(device)


    if is_training:
        memory = ReplayMemory(maxlen=10000)

    for episode in itertools.count():
        state, _ = env.reset()
        episode_reward = 0
        terminated = False
        while not terminated:
            # Next action:
            # (feed the observation to your agent here)
            action = env.action_space.sample()

            # Processing: terminated => done
            next_state, reward, terminated, _, _ = env.step(action)

            if is_training:
                # Store the experience in replay memory
                memory.append((state, action, next_state, reward, terminated))
            state = next_state
            episode_reward += reward

        print(f"Episode {episode+1}: Total Reward: {episode_reward}")


    # env.close()