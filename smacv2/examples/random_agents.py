import argparse
import time
import yaml
import numpy as np

from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Path to YAML configuration")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    env = StarCraftCapabilityEnvWrapper(**config["env_args"])

    try:
        env_info = env.get_env_info()
        n_agents = env_info["n_agents"]

        print(f"Configuration: {args.config}")
        print(f"Number of agents: {n_agents}")

        for e in range(args.episodes):
            env.reset()

            print(f"\n--- Episode {e + 1} ---")

            ally_names = {v: k for k, v in env.ally_unit_map.items()}
            enemy_names = {v: k for k, v in env.enemy_unit_map.items()}

            print("Ally team:", [ally_names[u.unit_type] for u in env.agents.values()])
            print("Enemy team:", [enemy_names[u.unit_type] for u in env.enemies.values()])

            terminated = False
            episode_reward = 0
            steps = 0

            print("Ally positions:")
            print(env.ally_start_positions)
            print("Enemy positions:")
            print(env.enemy_start_positions)

            while not terminated:
                if args.render:
                    env.render()
                    time.sleep(0.15)

                actions = []

                for agent_id in range(n_agents):
                    avail_actions = env.get_avail_agent_actions(agent_id)
                    avail_actions_ind = np.nonzero(avail_actions)[0]
                    action = np.random.choice(avail_actions_ind)
                    actions.append(action)

                reward, terminated, info = env.step(actions)

                episode_reward += reward
                steps += 1

            print(f"Total reward: {episode_reward:.2f}")
            print(f"Steps: {steps}")
            print(f"Battle won: {info.get('battle_won', False)}")

    finally:
        env.close()


if __name__ == "__main__":
    main()