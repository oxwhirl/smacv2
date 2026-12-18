from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from smacv2.env.pettingzoo import StarCraft2PZEnv


def main():
    """
    Runs an env object with random actions.
    """
    capability_config = {
        "n_units": 5,
        "n_enemies": 5,
        "team_gen": {
            "dist_type": "weighted_teams",
            "unit_types": ["marine", "marauder", "medivac"],
            "exception_unit_types": ["medivac"],
            "weights": [0.45, 0.45, 0.1],
            "observe": True,
        },
        "start_positions": {
            "dist_type": "surrounded_and_reflect",
            "p": 0.5,
            "map_x": 32,
            "map_y": 32,
        },
    }
    env = StarCraft2PZEnv.env(
        map_name="10gen_terran",
        capability_config=capability_config,
        # render_mode="human",  # Uncomment for rendering
    )
    episodes = 10

    total_reward = 0
    for _ in range(episodes):
        env.reset()
        for agent in env.agent_iter():
            # env.render()  # Uncomment for rendering

            obs, reward, terminated, truncated, info = env.last()
            total_reward += reward
            if terminated or truncated:
                action = None
            else:
                action = env.action_space(agent).sample(obs["action_mask"])
            env.step(action)

    env.close()

    print("Average total reward", total_reward / episodes)


if __name__ == "__main__":
    main()
