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
Core functions for the A*PO algorithm (Optimal Advantage Regression),
adapted to the multi-turn agent setting of verl-agent.

Reference: "Accelerating RL for LLM Reasoning with Optimal Advantage Regression"
(https://arxiv.org/abs/2505.20686), official repo Cornell-AGI/A-PO.

Trajectory-as-action mapping
----------------------------
In the original (single-turn) A*PO, one prompt->response is a state->action pair,
and the loss is a least-squares regression on the *optimal advantage*:

    loss = ( beta2 * (sum_t log pi_theta - sum_t log pi_ref)  +  V*(s)  -  r(s,a) )^2

In verl-agent, a single environment step is one row of the batch, and a full
multi-turn trajectory is the sequence of rows that share the same ``traj_uid``.
We treat the WHOLE trajectory as one A*PO action ``a`` taken from the initial
task ``s``:

    log pi(a|s)     = sum over all rows of the trajectory, over response tokens, of log pi
    r(s, a)         = the trajectory's episode return (``episode_rewards``)
    V*(s)           = the offline soft-value estimate for the task (keyed by gamefile)

Stage 1 (offline) estimates ``V*`` by sampling N trajectories from the reference
policy and taking the soft-value ``beta1 * log mean_i exp(R_i / beta1)``.

Stage 2 realizes the A*PO regression as an ADVANTAGE (GiGPO-style plug-in). The
gradient of the per-trajectory squared loss

    L_j = ( beta2 * Delta_j + V*_j - r_j )^2 ,   Delta_j = sum_rows sum_tok (logpi_theta - logpi_ref)

is  dL_j/dtheta = [ 2*beta2*(beta2*Delta_j + V*_j - r_j) ] * sum ∇logpi_theta .
Writing the bracket as a per-trajectory advantage

    A_j = - 2 * beta2 * ( beta2 * Delta_old_j + V*_j - r_j )

(Delta_old computed from the frozen rollout log-probs) and broadcasting A_j to every
response token of trajectory j, a STANDARD per-token policy-gradient / PPO loss
``-A_j * logpi_theta`` reproduces the A*PO gradient exactly at theta=theta_old (i.e.
at ppo_epochs=1, one update per batch — the A*PO paper's default). This keeps memory
constant (rows are independent, like GiGPO) instead of forwarding whole trajectories.
"""

import numpy as np
import torch


# ---------------------------------------------------------- #
# ------------------ Stage 1: V* estimation ---------------- #
# ---------------------------------------------------------- #
def soft_value_from_returns(returns, beta1: float) -> float:
    """Estimate the A*PO optimal soft-value V* from a set of reference-policy returns.

    Mirrors ``_process_values`` in the official A-PO ``rl_dataset.py``:
        - beta1 < 0  : V* = 0                       (disable the value baseline)
        - beta1 == 0 : V* = mean_i R_i              (plain average)
        - beta1 > 0  : V* = beta1 * log mean_i exp(R_i / beta1)   (soft optimal value)

    The soft-value is computed with a numerically stable log-mean-exp (subtracting
    the max before exponentiating), which the original code does not need because
    its rewards are in [0, 1] but which matters for larger agent returns
    (e.g. ALFWorld ``10 * won``).

    Args:
        returns: 1-D array-like of scalar trajectory returns sampled from the
            reference policy for a single task.
        beta1: temperature of the soft-value.

    Returns:
        The scalar V* for this task.
    """
    returns = np.asarray(returns, dtype=np.float64).reshape(-1)
    assert returns.size > 0, "soft_value_from_returns requires at least one return"

    if beta1 < 0:
        return 0.0
    if beta1 == 0:
        return float(returns.mean())

    # V* = beta1 * ( logsumexp(R / beta1) - log(n) ), stable via max-subtraction.
    scaled = returns / beta1
    m = scaled.max()
    logmeanexp = m + np.log(np.mean(np.exp(scaled - m)))
    return float(beta1 * logmeanexp)


# ---------------------------------------------------------- #
# --------- Stage 2: A*PO regression as an advantage ------- #
# ---------------------------------------------------------- #
def build_traj_local_index(traj_uid: np.ndarray):
    """Map an array of per-row ``traj_uid`` values to contiguous local integer ids.

    Returns:
        traj_local_index (np.ndarray[int64], shape (bs,)): row -> trajectory id in
            ``[0, num_traj)``, assigned in first-appearance order.
        num_traj (int): number of distinct trajectories.
    """
    uid2local = {}
    local = np.empty(len(traj_uid), dtype=np.int64)
    for i, uid in enumerate(traj_uid):
        if uid not in uid2local:
            uid2local[uid] = len(uid2local)
        local[i] = uid2local[uid]
    return local, len(uid2local)


def compute_apo_advantage(old_log_probs: torch.Tensor,
                          ref_log_prob: torch.Tensor,
                          response_mask: torch.Tensor,
                          traj_uid: np.ndarray,
                          v_star: torch.Tensor,
                          traj_reward: torch.Tensor,
                          beta2: float):
    """Compute the A*PO per-token advantage (driver-side, no gradient).

    For each trajectory (rows sharing ``traj_uid``):

        Delta_old_j = sum_{rows in j} sum_tok (old_log_probs - ref_log_prob) * mask
        A_j         = - 2 * beta2 * ( beta2 * Delta_old_j + V*_j - r_j )

    ``A_j`` is broadcast to every response token of trajectory j and returned as the
    ``advantages`` tensor for a standard per-token PPO loss. See the module docstring
    for why this equals the A*PO regression gradient at theta=theta_old.

    Args:
        old_log_probs: (bs, response_length) rollout log pi (frozen).
        ref_log_prob:  (bs, response_length) reference log pi (frozen).
        response_mask: (bs, response_length) 1 for valid response tokens.
        traj_uid:      (bs,) per-row trajectory id (non-tensor).
        v_star:        (bs,) per-row V* (constant within a trajectory).
        traj_reward:   (bs,) per-row episode return r (constant within a trajectory).
        beta2:         regression coefficient.

    Returns:
        advantages (bs, response_length), returns (bs, response_length) == advantages.
        metrics (dict of detached floats).
    """
    device = old_log_probs.device
    bs, response_length = old_log_probs.shape

    local_np, num_traj = build_traj_local_index(traj_uid)
    local = torch.as_tensor(local_np, dtype=torch.long, device=device)

    with torch.no_grad():
        # per-row sum over response tokens of (old_log_probs - ref_log_prob)
        per_row_delta = ((old_log_probs - ref_log_prob) * response_mask).sum(dim=-1)  # (bs,)
        # per-trajectory Delta_old
        delta = torch.zeros(num_traj, dtype=per_row_delta.dtype, device=device)
        delta = delta.index_add(0, local, per_row_delta)  # (num_traj,)

        # r_j and V*_j are constant within a trajectory: take them per-trajectory via scatter
        traj_r = torch.zeros(num_traj, dtype=traj_reward.dtype, device=device)
        traj_r.scatter_(0, local, traj_reward.to(device))
        traj_v = torch.zeros(num_traj, dtype=v_star.dtype, device=device)
        traj_v.scatter_(0, local, v_star.to(device))

        residual = beta2 * delta + traj_v - traj_r          # (num_traj,)
        traj_adv = -2.0 * beta2 * residual                  # (num_traj,)

        # broadcast per-trajectory advantage to each row, then to response tokens
        per_row_adv = traj_adv[local]                       # (bs,)
        advantages = per_row_adv.unsqueeze(-1).expand(bs, response_length) * response_mask

    metrics = {
        "actor/apo_delta": delta.mean().item(),
        "actor/apo_residual": residual.mean().item(),
        "actor/apo_advantage": traj_adv.mean().item(),
    }
    return advantages, advantages, metrics

