# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
A*PO Stage 1 (offline): estimate the optimal soft-value V*(s) per task.

Rolls out the FROZEN reference/base policy through the multi-turn ALFWorld loop,
collects each trajectory's episode return, groups returns by the stable task id
(``gamefile``), and writes a ``{gamefile: V*}`` JSON table consumed at training time.

This reuses the exact training rollout machinery (``TrajectoryCollector`` +
``RayPPOTrainer.init_workers`` for the actor worker group). We never call
``fit()`` or ``update_actor``, so the policy stays at the base checkpoint.

Usage (Hydra, same config as training):
    python3 -m apo.generate_v_star \
        --config-name ppo_trainer \
        <same overrides as the training run> \
        algorithm.apo.v_star_path=$HOME/data/verl-agent/apo/v_star_alfworld.json \
        algorithm.apo.beta1=0.5 \
        algorithm.apo.num_gen_to_use=8

Notes:
  * Coverage is DETERMINISTIC and zero-waste: the ALFWorld env workers are
    force-assigned specific gamefiles (via reset_to), so every game is sampled
    exactly ``num_gen_to_use`` times regardless of env.rollout.n. Parallelism =
    number of env workers = data.train_batch_size * env.rollout.n; set these large
    (e.g. train_batch_size=128, env.rollout.n=1) to keep the GPU busy.
  * ``trainer.resume_mode=disable`` guarantees the base model (no checkpoint load).
"""

import json
import os
from collections import defaultdict
from pprint import pprint

import hydra
import numpy as np
import ray
from omegaconf import OmegaConf

from apo import core_apo


@hydra.main(config_path="../verl/trainer/config", config_name="ppo_trainer", version_base=None)
def main(config):
    if not ray.is_initialized():
        from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    runner = OfflineVStarRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)
class OfflineVStarRunner:
    def run(self, config):
        from verl.utils.fs import copy_to_local
        from verl.utils import hf_processor, hf_tokenizer
        from agent_system.multi_turn_rollout import TrajectoryCollector
        from verl.trainer.ppo.ray_trainer import (
            RayPPOTrainer, ResourcePoolManager, Role,
        )
        from agent_system.reward_manager import EpisodeRewardManager
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
        from verl import DataProto

        OmegaConf.resolve(config)
        pprint(OmegaConf.to_container(config, resolve=True))

        # ---- guarantee the frozen base model (no checkpoint load) ----
        OmegaConf.set_struct(config, False)
        config.trainer.resume_mode = "disable"
        config.trainer.val_before_train = False
        v_star_path = config.algorithm.apo.v_star_path
        assert v_star_path, "algorithm.apo.v_star_path must be set (output JSON path)."
        beta1 = float(config.algorithm.apo.beta1)
        reward_scale = float(config.algorithm.apo.get("reward_scale", 1.0))
        OmegaConf.set_struct(config, True)

        local_path = copy_to_local(config.actor_rollout_ref.model.path,
                                   use_shm=config.actor_rollout_ref.model.get("use_shm", False))
        # NOTE: build the GPU worker group FIRST (init_workers below), and only THEN the 128
        # ALFWorld env workers. Building both at once starves the 20-CPU cgroup and makes the
        # FSDP/NCCL init of the two rollout ranks desync -> deadlock. Serializing them fixes the
        # flaky "Capturing CUDA graphs 100%" hang.
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        from verl.single_controller.ray import RayWorkerGroup
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker
        actor_rollout_cls = AsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else ActorRolloutRefWorker
        ray_worker_group_cls = RayWorkerGroup

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls),
            Role.Critic: ray.remote(CriticWorker),
        }
        global_pool_id = "global_pool"
        resource_pool_spec = {global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes}
        mapping = {Role.ActorRollout: global_pool_id, Role.Critic: global_pool_id}
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)
        val_reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=1, normalize_by_length=False)

        traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        trainer = RayPPOTrainer(
            config=config, tokenizer=tokenizer, processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn, val_reward_fn=val_reward_fn,
            train_dataset=train_dataset, val_dataset=val_dataset,
            collate_fn=collate_fn, train_sampler=train_sampler,
            device_name=config.trainer.device,
            traj_collector=traj_collector, envs=None, val_envs=None,
        )
        trainer.init_workers()  # build the GPU worker group FIRST (base weights + NCCL init)

        # Now build ONLY the train env workers (offline never validates — skipping the val
        # env set avoids a Ray actor-creation stall observed when val workers are scheduled
        # after the GPU group + 128 train workers have claimed the 20-CPU cgroup).
        import os as _os
        from functools import partial as _partial
        import agent_system.environments.env_manager as _em
        from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
        assert "alfworld" in config.env.env_name.lower(), \
            "A*PO offline V* generation currently supports ALFWorld only"
        _alf_cfg = _os.path.join(_os.path.dirname(_em.__file__),
                                 'env_package/alfworld/configs/config_tw.yaml')
        _group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
        _env_kwargs = {'eval_dataset': config.env.alfworld.eval_dataset}
        _resources = {k: v for k, v in config.env.resources_per_worker.items()}
        _train_envs = build_alfworld_envs(_alf_cfg, config.env.seed,
                                          config.data.train_batch_size, _group_n,
                                          is_train=True, env_kwargs=_env_kwargs,
                                          resources_per_worker=_resources)
        envs = _em.AlfWorldEnvironmentManager(_train_envs, _partial(alfworld_projection), config)
        trainer.envs = envs

        # ---- deterministic zero-waste coverage: visit each game exactly N times ----
        # We bypass textworld's random shuffled_cycle: each round, the num_workers env
        # workers are force-assigned specific gamefiles, so the full game set is covered
        # with exactly `num_gen_to_use` samples per game (no coupon-collector waste).
        game_files = list(trainer.envs.get_game_files())
        num_workers = trainer.envs.num_envs
        N = int(config.algorithm.apo.num_gen_to_use)
        print(f"[A*PO offline] {len(game_files)} games x {N} samples via {num_workers} "
              f"parallel workers")

        # flat assignment list: each game repeated N times
        slots = [gf for gf in game_files for _ in range(N)]
        num_rounds = (len(slots) + num_workers - 1) // num_workers
        print(f"[A*PO offline] {len(slots)} rollouts over {num_rounds} rounds")

        # a reusable gen_batch template (dummy prompts; only its size/keys matter — the
        # actual game comes from the forced reset, and we read gamefile back from infos)
        template_dict = next(iter(trainer.train_dataloader))

        def build_gen_batch():
            b = DataProto.from_single_dict(template_dict)
            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
            for k in ["multi_modal_data", "raw_prompt", "tools_kwargs", "env_kwargs"]:
                if k in b.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append(k)
            return b.pop(batch_keys=batch_keys_to_pop, non_tensor_batch_keys=non_tensor_batch_keys_to_pop)

        returns_by_gamefile = defaultdict(list)
        for r in range(num_rounds):
            round_slots = slots[r * num_workers:(r + 1) * num_workers]
            # pad the last round so exactly num_workers games are assigned (extras are
            # capped below, so they add no bias)
            if len(round_slots) < num_workers:
                round_slots = round_slots + slots[:num_workers - len(round_slots)]

            trainer.envs.set_forced_gamefiles(round_slots)
            out = trainer.traj_collector.multi_turn_loop(
                gen_batch=build_gen_batch(),
                actor_rollout_wg=trainer.actor_rollout_wg,
                envs=trainer.envs,
                is_train=True,
            )

            traj_uid = out.non_tensor_batch["traj_uid"]
            episode_rewards = out.non_tensor_batch["episode_rewards"].astype(np.float32)
            gamefile = out.non_tensor_batch.get("gamefile", None)
            if gamefile is None:
                raise RuntimeError("gamefile missing from rollout; ensure ALFWorld env "
                                   "and the rollout loop expose extra.gamefile.")

            # one (gamefile, return) per trajectory; cap at N samples/game (drop overflow)
            _, first_idx = np.unique(traj_uid, return_index=True)
            for i in first_idx:
                gf = gamefile[i]
                if gf is not None and len(returns_by_gamefile[gf]) < N:
                    returns_by_gamefile[gf].append(float(episode_rewards[i]))

            covered = sum(1 for v in returns_by_gamefile.values() if len(v) >= N)
            print(f"[A*PO offline] round {r + 1}/{num_rounds}: "
                  f"{covered}/{len(game_files)} games fully covered")

        # ---- compute V* per gamefile ----
        # Normalize returns to A*PO's scale (r/reward_scale) BEFORE the soft-value, so the
        # stored V* is on the same [0,1] scale as the training reward (r/reward_scale).
        v_star_table = {
            gf: core_apo.soft_value_from_returns(np.array(rs) / reward_scale, beta1)
            for gf, rs in returns_by_gamefile.items()
        }
        counts = {gf: len(rs) for gf, rs in returns_by_gamefile.items()}
        print(f"[A*PO offline] computed V* for {len(v_star_table)} gamefiles "
              f"(reward_scale={reward_scale}); "
              f"samples/gamefile min={min(counts.values())} max={max(counts.values())}")

        os.makedirs(os.path.dirname(os.path.abspath(v_star_path)), exist_ok=True)
        with open(v_star_path, "w") as f:
            json.dump(v_star_table, f)
        print(f"[A*PO offline] wrote V* table -> {v_star_path}")


if __name__ == "__main__":
    main()
