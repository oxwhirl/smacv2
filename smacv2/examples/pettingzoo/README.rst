SMAC on PettingZoo
==================

This example shows how to run SMAC environments with PettingZoo multi-agent API.

Instructions
------------

To get started, first install PettingZoo with ``pip install pettingzoo``.

The SMAC environment for PettingZoo, ``StarCraft2PZEnv``, can be initialized with two different API templates.
    * **AEC**: PettingZoo is based in the *Agent Environment Cycle* game model, more information about "AEC" can be read in the following `paper <https://arxiv.org/abs/2009.13051>`_. To create a SMAC environment as an "AEC" PettingZoo game model use: ::

        from smacv2.env.pettingzoo import StarCraft2PZEnv

        env = StarCraft2PZEnv.env()

    * **Parallel**: PettingZoo also supports parallel environments where all agents have simultaneous actions and observations. This type of environment can be created as follows: ::

        from smacv2.env.pettingzoo import StarCraft2PZEnv

        env = StarCraft2PZEnv.parallel_env()

Both take the arguments of ``StarCraft2Env``. Passing a ``capability_config`` creates a SMACv2 scenario, as with ``StarCraftCapabilityEnvWrapper``, e.g. ``StarCraft2PZEnv.env(map_name="10gen_terran", capability_config=capability_config)``. Agents are named ``agent_0`` to ``agent_{n-1}``, and each observation is a dict with the agent's ``observation`` and the ``action_mask`` of its available actions.

`pettingzoo_demo.py` has an example of a SMACv2 scenario being used as a PettingZoo "AEC" environment. With ``render_mode="human"`` and ``env.render()`` it is possible to output an instance of the environment as a frame in pygame. This is useful for debugging purposes.

| See https://pettingzoo.farama.org/api/ for more documentation.
