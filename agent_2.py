import torch
import pygame
from rocket_env import SimpleRocketEnv
from train import DQNAgent

MODEL_PATH = "models/DuelingDQN_model.pt"
VARIANT = "DuelingDQN" 

# Initialize environment with rendering
env = SimpleRocketEnv(render_mode="human")
obs_dim = env.observation_space.shape[0]
n_actions = env.action_space.n

# Load trained agent
agent = DQNAgent(obs_dim, n_actions, variant=VARIANT)
checkpoint = torch.load(MODEL_PATH, map_location="cpu")
agent.online_net.load_state_dict(checkpoint["online_state"])
agent.target_net.load_state_dict(checkpoint["target_state"])

# Reset environment
state, _ = env.reset()
done = False
truncated = False
clock = pygame.time.Clock()
running = True

# Episode tracking
episode_num = 1
step_count = 0
total_reward = 0.0

print(f"\n{'='*50}")
print(f"Starting Episode {episode_num}")
print(f"{'='*50}\n")

# Main game loop
while running:
    # Handle quit events so pygame window stays alive
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            done = True
            truncated = True
    
    if not (done or truncated):
        # Agent picks an action
        action = agent.act(state, epsilon=0.0)
        
        # Step the environment
        next_state, reward, done, truncated, info = env.step(action)
        total_reward += reward
        step_count += 1
        state = next_state
        
        # Check if episode ended
        if done or truncated:
            print(f"\n{'='*50}")
            print(f"Episode {episode_num} Complete!")
            print(f"Steps: {step_count}")
            print(f"Total Reward: {total_reward:.2f}")
            print(f"{'='*50}\n")
            
            # Reset for next episode
            episode_num += 1
            step_count = 0
            total_reward = 0.0
            state, _ = env.reset()
            done = False
            truncated = False
            
            print(f"Starting Episode {episode_num}")
            print(f"{'='*50}\n")
    
    # Render regardless (so it doesn't instantly close)
    env.render()
    clock.tick(50)  # ~50 FPS

env.close()
print("\n" + "="*50)
print("Game ended.")
print(f"Total episodes completed: {episode_num - 1}")
print("="*50)