set -x
ENGINE=${1:-vllm}
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

# A*PO is realized as an advantage plug-in (GiGPO-style): rows stay independent, memory is
# constant, so this uses the same actor/batch settings as the GiGPO example (no OOM risk).

LOG_DIR=/inspire/hdd/project/realtimedecisionmaking/cyjy/results
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/alfworld_apo_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

num_cpus_per_env_worker=0.05 # CPU per env worker (cgroup-limited box; see gigpo script note).

train_data_size=16
val_data_size=128
group_size=8            # OFFLINE: V* samples per game AND parallelism (16 x 8 = 128 workers)
train_group_size=1      # TRAINING: A*PO uses 1 generation per prompt (the paper's speedup).
                        #   V* comes from the offline table, so no online group is needed.

# A*PO hyperparameters (https://arxiv.org/abs/2505.20686)
beta1=0.5               # offline soft-value temperature: V* = beta1 * logmeanexp(R / beta1)
beta2=1e-3              # regression coefficient in the A*PO loss
V_STAR_PATH=$HOME/data/verl-agent/apo/v_star_alfworld.json

MODEL_PATH=/inspire/hdd/project/realtimedecisionmaking/cyjy/models/Qwen2.5-1.5B-Instruct

# We only use data preparation to indicate the modality and the data size.
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

##############################################################################
# A*PO Stage 1 (offline): estimate the optimal soft-value V*(s) per task.
# Rolls out the FROZEN base policy through ALFWorld, groups returns by gamefile,
# and writes {gamefile: V*} to $V_STAR_PATH.  num_passes * group_size samples/task.
# SKIP if $V_STAR_PATH already exists (offline V* is a one-time ~20h cost, reusable
# across training runs). Delete the file to force regeneration.
##############################################################################
if [ -f "$V_STAR_PATH" ]; then
    echo "[A*PO] V* table already exists at $V_STAR_PATH ($(python3 -c "import json;print(len(json.load(open('$V_STAR_PATH'))))" 2>/dev/null) gamefiles) -- SKIPPING Stage 1."
else
python3 -m apo.generate_v_star \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=8 \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    algorithm.adv_estimator=apo \
    algorithm.apo.beta1=${beta1} \
    algorithm.apo.beta2=${beta2} \
    algorithm.apo.reward_scale=10.0 \
    algorithm.apo.v_star_path=${V_STAR_PATH} \
    algorithm.apo.num_gen_to_use=${group_size} \
    +apo_generate.num_passes=1 \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=50 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.logger=['console']
fi

##############################################################################
# A*PO Stage 2 (online): train with the dedicated trajectory-level regression
# actor (advantage plug-in), using the offline V* table.
##############################################################################
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=apo \
    algorithm.apo.beta1=${beta1} \
    algorithm.apo.beta2=${beta2} \
    algorithm.apo.reward_scale=10.0 \
    algorithm.apo.v_star_path=${V_STAR_PATH} \
    algorithm.apo.num_gen_to_use=${group_size} \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=50 \
    env.rollout.n=$train_group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='verl_agent_alfworld' \
    trainer.experiment_name='apo_qwen2.5_1.5b' \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True $@
