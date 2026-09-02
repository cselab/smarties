#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2018 ETH Zurich
# Copyright (c) 2026 Liu Haobo
"""Source-guided PyTorch/CUDA reference implementation of Smarties V-RACER.

This module deliberately contains no environment or experiment orchestration.
It implements the continuous-action equations, replay bookkeeping, residual
network and optimizer used by the Smarties sources pinned in README.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
from torch import nn


SMARTIES_NN_EPS = float(np.finfo(np.float32).eps)
SMARTIES_LATENT_MAX = 8.31776613503286
SMARTIES_LOG_RHO_MIN = -7.0
SMARTIES_LOG_RHO_MAX = 7.0


def value_to_network(value: torch.Tensor) -> torch.Tensor:
    """Smarties RACER value transform (RACER_common.cpp)."""
    magnitude = torch.abs(value)
    transformed = 1.0e-2 * magnitude + torch.sqrt(1.0 + magnitude) - 1.0
    return torch.copysign(transformed, value)


def network_to_value(network_value: torch.Tensor) -> torch.Tensor:
    """Inverse Smarties RACER value transform."""
    magnitude = torch.abs(network_value)
    unscaled = 100.0 * (magnitude + 51.0) - 100.0 * torch.sqrt(
        2601.0 + 100.0 * magnitude
    )
    return torch.copysign(unscaled, network_value)


def network_to_value_derivative(network_value: torch.Tensor) -> torch.Tensor:
    """Derivative used explicitly by Smarties for the value-output gradient."""
    return 100.0 - 5000.0 / torch.sqrt(
        2601.0 + 100.0 * torch.abs(network_value)
    )


def cheap_softplus(raw: torch.Tensor) -> torch.Tensor:
    """Positive mapping selected by SMARTIES_CHEAP_SOFTPLUS."""
    return 0.5 * (raw + torch.sqrt(1.0 + raw * raw))


def cheap_softplus_inverse(positive: torch.Tensor) -> torch.Tensor:
    return (positive * positive - 0.25) / positive


def cheap_softplus_derivative(raw: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + raw / torch.sqrt(1.0 + raw * raw))


def clipped_latent_mean(mean: torch.Tensor) -> torch.Tensor:
    return torch.clamp(mean, -SMARTIES_LATENT_MAX, SMARTIES_LATENT_MAX)


def latent_gaussian_log_prob(
    latent_action: torch.Tensor,
    mean: torch.Tensor,
    stdev: torch.Tensor,
) -> torch.Tensor:
    """Gaussian part of SquashedNormalPolicy::logProb.

    The tanh Jacobian is omitted because it cancels exactly in the current to
    behavior likelihood ratio used by V-RACER.
    """
    normalized = (latent_action - mean) / stdev
    return -0.5 * normalized * normalized - torch.log(stdev) - 0.5 * math.log(
        2.0 * math.pi
    )


def importance_ratio(
    latent_action: torch.Tensor,
    current_mean: torch.Tensor,
    current_stdev: torch.Tensor,
    behavior_mean: torch.Tensor,
    behavior_stdev: torch.Tensor,
) -> torch.Tensor:
    current_logp = latent_gaussian_log_prob(
        latent_action, clipped_latent_mean(current_mean), current_stdev
    )
    behavior_logp = latent_gaussian_log_prob(
        latent_action, behavior_mean, behavior_stdev
    )
    log_ratio = torch.sum(current_logp - behavior_logp, dim=-1)
    return torch.exp(
        torch.clamp(log_ratio, SMARTIES_LOG_RHO_MIN, SMARTIES_LOG_RHO_MAX)
    )


def opposite_kl_current_to_behavior(
    current_mean: torch.Tensor,
    current_stdev: torch.Tensor,
    behavior_mean: torch.Tensor,
    behavior_stdev: torch.Tensor,
) -> torch.Tensor:
    """D_KL(pi_current || mu_behavior), selected by SMARTIES_OPPOSITE_KL."""
    variance_ratio = (current_stdev / behavior_stdev) ** 2
    squared_mean = ((current_mean - behavior_mean) / behavior_stdev) ** 2
    per_action = 0.5 * (
        variance_ratio - 1.0 + squared_mean - torch.log(variance_ratio)
    )
    return torch.sum(per_action, dim=-1)


def refer_bounds(
    gradient_step: int,
    clip_importance_weight: float,
    anneal_rate: float,
) -> tuple[float, float]:
    annealed_clip = clip_importance_weight / (
        1.0 + float(gradient_step) * anneal_rate
    )
    cmax = 1.0 + annealed_clip
    return cmax, 1.0 / cmax


def update_refer_beta(
    beta: float,
    far_policy_fraction: float,
    *,
    penal_tolerance: float,
    batch_size: int,
    maximum_replay_size: int,
    stored_transitions: int,
) -> float:
    """MemoryProcessing::updateCounters fixed-point beta update."""
    data_size = max(float(maximum_replay_size), float(stored_transitions))
    learn_refer = 0.1 * float(batch_size) / data_size
    decrease = far_policy_fraction > penal_tolerance
    if decrease:
        return (1.0 - min(learn_refer, beta)) * beta
    return (1.0 - min(learn_refer, beta)) * beta + min(
        learn_refer, 1.0 - beta
    )


def compute_retrace(
    rewards_after_state: np.ndarray,
    state_values: np.ndarray,
    importance_weights: np.ndarray,
    *,
    terminal: bool,
    gamma: float,
    retrace_lambda: float,
    action_advantages: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute a complete Smarties episode returnEstimator array.

    ``rewards_after_state`` has N entries r_1..r_N. The other arrays have
    N+1 entries for states s_0..s_N. The final importance weight is normally
    zero, matching Episode::finalize. Zero-advantage V-RACER passes no explicit
    action advantages.
    """
    rewards = np.asarray(rewards_after_state, dtype=np.float64)
    values = np.asarray(state_values, dtype=np.float64)
    rhos = np.asarray(importance_weights, dtype=np.float64)
    n_steps = rewards.shape[0]
    if values.shape != (n_steps + 1,):
        raise ValueError("state_values must have N+1 entries")
    if rhos.shape != (n_steps + 1,):
        raise ValueError("importance_weights must have N+1 entries")
    if action_advantages is None:
        advantages = np.zeros(n_steps + 1, dtype=np.float64)
    else:
        advantages = np.asarray(action_advantages, dtype=np.float64)
        if advantages.shape != (n_steps + 1,):
            raise ValueError("action_advantages must have N+1 entries")

    returns = np.zeros(n_steps + 1, dtype=np.float64)
    if terminal:
        returns[-1] = 0.0
    else:
        returns[-1] = values[-1]

    for t in range(n_steps - 1, -1, -1):
        continuation = min(1.0, rhos[t + 1]) * (
            returns[t + 1] - advantages[t + 1] - values[t + 1]
        )
        returns[t] = rewards[t] + gamma * (
            values[t + 1] + retrace_lambda * continuation
        )
    return returns


@dataclass(frozen=True)
class VRACERBatchTerms:
    value: torch.Tensor
    advantage: torch.Tensor
    importance_weight: torch.Tensor
    kl_divergence: torch.Tensor
    far_policy: torch.Tensor
    value_output_gradient: torch.Tensor
    mean_output_gradient: torch.Tensor
    stdev_raw_output_gradient: torch.Tensor


def vracer_batch_output_gradients(
    network_value: torch.Tensor,
    current_mean: torch.Tensor,
    stdev_raw: torch.Tensor,
    latent_action: torch.Tensor,
    behavior_mean: torch.Tensor,
    behavior_stdev: torch.Tensor,
    return_estimate: torch.Tensor,
    *,
    beta: float,
    cmax: float,
    cinv: float,
) -> VRACERBatchTerms:
    """Exact output-layer ascent gradients from RACER_train.cpp.

    Importance weights, return targets, and all coefficients are treated as
    stored replay quantities. The returned tensors are intended as explicit
    ``grad_tensors`` for a backward pass; no derivative is taken through rho,
    KL coefficients, or the return estimate.
    """
    if network_value.ndim != 1:
        raise ValueError("network_value must be [batch]")
    if current_mean.ndim != 2:
        raise ValueError("current_mean must be [batch, action_dim]")
    if current_mean.shape[0] != network_value.shape[0]:
        raise ValueError("batch dimensions do not match")

    if stdev_raw.ndim == 1:
        raw = stdev_raw.unsqueeze(0).expand_as(current_mean)
    elif stdev_raw.shape == current_mean.shape:
        raw = stdev_raw
    else:
        raise ValueError("stdev_raw must be [action_dim] or [batch, action_dim]")
    stdev = cheap_softplus(raw)

    with torch.no_grad():
        value = network_to_value(network_value)
        advantage = return_estimate - value
        rho = importance_ratio(
            latent_action,
            current_mean,
            stdev,
            behavior_mean,
            behavior_stdev,
        )
        kl = opposite_kl_current_to_behavior(
            current_mean, stdev, behavior_mean, behavior_stdev
        )
        far = torch.logical_or(rho > cmax, rho < cinv)
        accepted = (~far).to(network_value.dtype)

        value_grad = (
            accepted
            * beta
            * torch.minimum(torch.ones_like(rho), rho)
            * advantage
            * network_to_value_derivative(network_value)
        )

        clipped_mean = clipped_latent_mean(current_mean)
        inv_stdev = 1.0 / stdev
        dlogp_dmean = (latent_action - current_mean) * inv_stdev**2
        normalized = (latent_action - clipped_mean) * inv_stdev
        dlogp_dstdev = (normalized**2 - 1.0) * inv_stdev
        dstdev_draw = cheap_softplus_derivative(raw)
        dlogp_draw = dlogp_dstdev * dstdev_draw

        policy_coefficient = advantage * torch.minimum(
            torch.full_like(rho, cmax), rho
        )
        policy_coefficient = accepted * policy_coefficient

        inv_behavior_variance = behavior_stdev**-2
        dkl_dmean = (current_mean - behavior_mean) * inv_behavior_variance
        dkl_dstdev = (inv_behavior_variance - inv_stdev**2) * stdev
        dkl_draw = dkl_dstdev * dstdev_draw

        mean_grad = (
            beta * policy_coefficient.unsqueeze(-1) * dlogp_dmean
            - (1.0 - beta) * dkl_dmean
        )
        raw_stdev_grad = (
            beta * policy_coefficient.unsqueeze(-1) * dlogp_draw
            - (1.0 - beta) * dkl_draw
        )

        upper_block = torch.logical_and(
            current_mean >= SMARTIES_LATENT_MAX,
            policy_coefficient.unsqueeze(-1) * dlogp_dmean > 0.0,
        )
        lower_block = torch.logical_and(
            current_mean <= -SMARTIES_LATENT_MAX,
            policy_coefficient.unsqueeze(-1) * dlogp_dmean < 0.0,
        )
        policy_mean_part = (
            beta * policy_coefficient.unsqueeze(-1) * dlogp_dmean
        )
        policy_mean_part = torch.where(
            torch.logical_or(upper_block, lower_block),
            torch.zeros_like(policy_mean_part),
            policy_mean_part,
        )
        mean_grad = policy_mean_part - (1.0 - beta) * dkl_dmean

    return VRACERBatchTerms(
        value=value,
        advantage=advantage,
        importance_weight=rho,
        kl_divergence=kl,
        far_policy=far,
        value_output_gradient=value_grad,
        mean_output_gradient=mean_grad,
        stdev_raw_output_gradient=raw_stdev_grad,
    )


class SmartiesVRACERNetwork(nn.Module):
    """The compiled-default Jiao-capsule V-RACER network topology."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int = 1,
        hidden_dim: int = 128,
        output_weight_prefactor: float = 1.0e-3,
        initial_stdev: float = math.sqrt(0.2),
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim, device=device, dtype=dtype)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim, device=device, dtype=dtype)
        self.residual_weight = nn.Parameter(
            torch.ones(self.hidden_dim, device=device, dtype=dtype)
        )
        self.residual_bias = nn.Parameter(
            torch.zeros(self.hidden_dim, device=device, dtype=dtype)
        )
        self.output = nn.Linear(
            self.hidden_dim,
            1 + self.action_dim,
            device=device,
            dtype=dtype,
        )
        raw_initial = (initial_stdev * initial_stdev - 0.25) / initial_stdev
        self.stdev_raw = nn.Parameter(
            torch.full((self.action_dim,), raw_initial, device=device, dtype=dtype)
        )
        self.reset_smarties_parameters(output_weight_prefactor)

    def reset_smarties_parameters(self, output_weight_prefactor: float) -> None:
        with torch.no_grad():
            hidden1_bound = math.sqrt(
                6.0 / (float(self.input_dim) + float(self.hidden_dim))
            )
            hidden2_bound = math.sqrt(6.0 / (2.0 * float(self.hidden_dim)))
            output_bound = float(output_weight_prefactor) * math.sqrt(
                1.0 / float(self.hidden_dim)
            )
            self.fc1.weight.uniform_(-hidden1_bound, hidden1_bound)
            self.fc1.bias.zero_()
            self.fc2.weight.uniform_(-hidden2_bound, hidden2_bound)
            self.fc2.bias.zero_()
            self.residual_weight.fill_(1.0)
            self.residual_bias.zero_()
            self.output.weight.uniform_(-output_bound, output_bound)
            self.output.bias.zero_()

    def forward(self, standardized_observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden1 = torch.tanh(self.fc1(standardized_observation))
        hidden2 = torch.tanh(self.fc2(hidden1))
        residual = hidden2 + hidden1 * self.residual_weight + self.residual_bias
        outputs = self.output(residual)
        return outputs[..., 0], outputs[..., 1:]

    def policy_stdev(self) -> torch.Tensor:
        return cheap_softplus(self.stdev_raw)

    @torch.no_grad()
    def deterministic_action(self, standardized_observation: torch.Tensor) -> torch.Tensor:
        _, mean = self(standardized_observation)
        return torch.tanh(clipped_latent_mean(mean))


class SmartiesAdamAscent:
    """Smarties Optimizer.cpp Adam update, including compile-time tweaks."""

    def __init__(
        self,
        parameters: Iterable[nn.Parameter],
        *,
        learning_rate: float,
        batch_size: int,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = SMARTIES_NN_EPS,
        anneal_rate: float = 5.0e-7,
    ) -> None:
        self.parameters = list(parameters)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.weight_decay = float(weight_decay)
        self.anneal_rate = float(anneal_rate)
        self.step_count = 0
        self.beta1_power = self.beta1
        self.beta2_power = self.beta2
        self.first_moment = [torch.zeros_like(p) for p in self.parameters]
        self.second_moment = [torch.zeros_like(p) for p in self.parameters]

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        annealed_lr = self.learning_rate / (
            1.0 + float(self.step_count) * self.anneal_rate
        )
        corrected_lr = annealed_lr * math.sqrt(1.0 - self.beta2_power) / (
            1.0 - self.beta1_power
        )
        inverse_batch = 1.0 / float(self.batch_size)

        active = [
            (parameter, first, second)
            for parameter, first, second in zip(
                self.parameters, self.first_moment, self.second_moment
            )
            if parameter.grad is not None
        ]
        if active:
            parameters = [item[0] for item in active]
            first_moments = [item[1] for item in active]
            second_moments = [item[2] for item in active]
            gradients = torch._foreach_mul(
                [parameter.grad for parameter in parameters], inverse_batch
            )

            # Smarties stores all network weights in one contiguous array. The
            # foreach operations preserve its elementwise update while issuing
            # one fused CUDA operation across PyTorch's parameter tensors.
            torch._foreach_mul_(first_moments, self.beta1)
            torch._foreach_add_(
                first_moments, gradients, alpha=1.0 - self.beta1
            )
            torch._foreach_mul_(second_moments, self.beta2)
            torch._foreach_addcmul_(
                second_moments,
                gradients,
                gradients,
                value=1.0 - self.beta2,
            )
            first_squared = torch._foreach_mul(first_moments, first_moments)
            torch._foreach_maximum_(second_moments, first_squared)
            numerator = torch._foreach_mul(first_moments, self.beta1)
            torch._foreach_add_(
                numerator, gradients, alpha=1.0 - self.beta1
            )
            denominator = torch._foreach_sqrt(second_moments)
            torch._foreach_add_(denominator, SMARTIES_NN_EPS)
            normalized = torch._foreach_div(numerator, denominator)
            updates = torch._foreach_add(
                normalized, parameters, alpha=-self.weight_decay
            )
            torch._foreach_add_(parameters, updates, alpha=corrected_lr)

        self.beta1_power *= self.beta1
        self.beta2_power *= self.beta2
        if self.beta1_power < SMARTIES_NN_EPS:
            self.beta1_power = 0.0
        if self.beta2_power < SMARTIES_NN_EPS:
            self.beta2_power = 0.0


@dataclass
class VRACEREpisode:
    observations: np.ndarray
    latent_actions: np.ndarray
    behavior_means: np.ndarray
    behavior_stdevs: np.ndarray
    rewards: np.ndarray
    state_values: np.ndarray
    return_estimates: np.ndarray
    importance_weights: np.ndarray
    kl_divergences: np.ndarray
    terminal: bool
    episode_id: int

    @property
    def transitions(self) -> int:
        return int(self.rewards.shape[0])

    def validate(self) -> None:
        n = self.transitions
        if self.observations.shape[0] != n + 1:
            raise ValueError("episode observations must have N+1 states")
        if self.latent_actions.shape[0] != n:
            raise ValueError("episode must have N latent actions")
        if self.behavior_means.shape != self.latent_actions.shape:
            raise ValueError("behavior mean shape mismatch")
        if self.behavior_stdevs.shape != self.latent_actions.shape:
            raise ValueError("behavior stdev shape mismatch")
        for name, value in (
            ("state_values", self.state_values),
            ("return_estimates", self.return_estimates),
            ("importance_weights", self.importance_weights),
            ("kl_divergences", self.kl_divergences),
        ):
            if value.shape != (n + 1,):
                raise ValueError(f"{name} must have N+1 entries")


class SmartiesEpisodeReplay:
    """Complete-episode FIFO replay with Smarties-style stored properties."""

    def __init__(self, maximum_transitions: int, observation_dim: int) -> None:
        self.maximum_transitions = int(maximum_transitions)
        self.observation_dim = int(observation_dim)
        self.episodes: list[VRACEREpisode] = []
        self.total_transitions = 0
        self.state_mean = np.zeros(self.observation_dim, dtype=np.float64)
        self.state_stdev = np.ones(self.observation_dim, dtype=np.float64)
        self.reward_mean = 0.0
        self.reward_stdev = 1.0
        self.initialized_statistics = False
        self._cumulative_lengths = np.empty(0, dtype=np.int64)
        self._map_dirty = True
        self._far_flags: list[np.ndarray] = []
        self.far_count = 0
        self._flat_cache: Optional[dict[str, np.ndarray]] = None

    @property
    def state_scale(self) -> np.ndarray:
        return 1.0 / self.state_stdev

    @property
    def reward_scale(self) -> float:
        return 1.0 / self.reward_stdev

    def standardize(self, observations: np.ndarray) -> np.ndarray:
        values = np.asarray(observations, dtype=np.float64)
        return (values - self.state_mean) * self.state_scale

    def scale_rewards(self, rewards: np.ndarray) -> np.ndarray:
        return (np.asarray(rewards, dtype=np.float64) - self.reward_mean) * self.reward_scale

    def add_episode(self, episode: VRACEREpisode, *, cmax: float, cinv: float) -> None:
        self._sync_flat_dynamic_to_episodes()
        episode.validate()
        if episode.observations.shape[1] != self.observation_dim:
            raise ValueError("episode observation dimension mismatch")
        self.episodes.append(episode)
        self.total_transitions += episode.transitions
        flags = np.logical_or(
            episode.importance_weights[:-1] > cmax,
            episode.importance_weights[:-1] < cinv,
        )
        self._far_flags.append(flags)
        self.far_count += int(np.count_nonzero(flags))
        self._map_dirty = True
        self._flat_cache = None

    def _sync_flat_dynamic_to_episodes(self) -> None:
        if self._flat_cache is None:
            return
        offset = 0
        for episode in self.episodes:
            end = offset + episode.transitions
            episode.state_values[:-1] = self._flat_cache["state_values"][offset:end]
            episode.return_estimates[:-1] = self._flat_cache["return_estimates"][offset:end]
            episode.importance_weights[:-1] = self._flat_cache["importance_weights"][offset:end]
            episode.kl_divergences[:-1] = self._flat_cache["kl_divergences"][offset:end]
            offset = end
        if offset != self.total_transitions:
            raise RuntimeError("flat replay cache length mismatch")

    def _ensure_flat_cache(self) -> dict[str, np.ndarray]:
        if self._flat_cache is not None:
            return self._flat_cache
        if not self.episodes:
            raise RuntimeError("cannot flatten empty replay")
        self._flat_cache = {
            "observations": np.concatenate(
                [episode.observations[:-1] for episode in self.episodes], axis=0
            ),
            "latent_actions": np.concatenate(
                [episode.latent_actions for episode in self.episodes], axis=0
            ),
            "behavior_means": np.concatenate(
                [episode.behavior_means for episode in self.episodes], axis=0
            ),
            "behavior_stdevs": np.concatenate(
                [episode.behavior_stdevs for episode in self.episodes], axis=0
            ),
            "state_values": np.concatenate(
                [episode.state_values[:-1] for episode in self.episodes], axis=0
            ),
            "return_estimates": np.concatenate(
                [episode.return_estimates[:-1] for episode in self.episodes], axis=0
            ),
            "importance_weights": np.concatenate(
                [episode.importance_weights[:-1] for episode in self.episodes], axis=0
            ),
            "kl_divergences": np.concatenate(
                [episode.kl_divergences[:-1] for episode in self.episodes], axis=0
            ),
            "far_flags": np.concatenate(self._far_flags, axis=0),
        }
        for name, values in self._flat_cache.items():
            if values.shape[0] != self.total_transitions:
                raise RuntimeError(f"flat cache {name} length mismatch")
        return self._flat_cache

    def _refresh_map(self) -> None:
        if not self._map_dirty:
            return
        self._cumulative_lengths = np.cumsum(
            [episode.transitions for episode in self.episodes], dtype=np.int64
        )
        self._map_dirty = False

    def sample_indices(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.total_transitions <= 0:
            raise RuntimeError("cannot sample empty replay")
        self._refresh_map()
        flat = rng.integers(0, self.total_transitions, size=int(batch_size))
        episode_indices = np.searchsorted(self._cumulative_lengths, flat, side="right")
        previous = np.where(
            episode_indices == 0,
            0,
            self._cumulative_lengths[np.maximum(episode_indices - 1, 0)],
        )
        steps = flat - previous
        return episode_indices.astype(np.int64), steps.astype(np.int64)

    def sample_flat_indices(
        self, batch_size: int, rng: np.random.Generator
    ) -> np.ndarray:
        if self.total_transitions <= 0:
            raise RuntimeError("cannot sample empty replay")
        return rng.integers(
            0, self.total_transitions, size=int(batch_size), dtype=np.int64
        )

    def gather_flat(self, flat_indices: np.ndarray) -> dict[str, np.ndarray]:
        cache = self._ensure_flat_cache()
        indices = np.asarray(flat_indices, dtype=np.int64)
        return {
            name: cache[name][indices]
            for name in (
                "observations",
                "latent_actions",
                "behavior_means",
                "behavior_stdevs",
                "return_estimates",
            )
        }

    def gather(
        self, episode_indices: np.ndarray, steps: np.ndarray
    ) -> dict[str, np.ndarray]:
        pairs = list(zip(episode_indices.tolist(), steps.tolist()))
        return {
            "observations": np.stack(
                [self.episodes[e].observations[t] for e, t in pairs]
            ),
            "latent_actions": np.stack(
                [self.episodes[e].latent_actions[t] for e, t in pairs]
            ),
            "behavior_means": np.stack(
                [self.episodes[e].behavior_means[t] for e, t in pairs]
            ),
            "behavior_stdevs": np.stack(
                [self.episodes[e].behavior_stdevs[t] for e, t in pairs]
            ),
            "return_estimates": np.asarray(
                [self.episodes[e].return_estimates[t] for e, t in pairs],
                dtype=np.float64,
            ),
        }

    def update_sampled_properties(
        self,
        episode_indices: np.ndarray,
        steps: np.ndarray,
        *,
        values: np.ndarray,
        importance_weights: np.ndarray,
        kl_divergences: np.ndarray,
        cmax: float,
        cinv: float,
    ) -> None:
        self._sync_flat_dynamic_to_episodes()
        # Duplicates in a minibatch have identical current-network properties.
        # Update each stored transition once so the far-policy counter remains
        # a count of replay entries, not a count of samples.
        latest: dict[tuple[int, int], tuple[float, float, float]] = {}
        for e, t, value, rho, kl in zip(
            episode_indices.tolist(),
            steps.tolist(),
            np.asarray(values).tolist(),
            np.asarray(importance_weights).tolist(),
            np.asarray(kl_divergences).tolist(),
        ):
            latest[(int(e), int(t))] = (float(value), float(rho), float(kl))
        for (e, t), (value, rho, kl) in latest.items():
            old_far = bool(self._far_flags[e][t])
            new_far = bool(rho > cmax or rho < cinv)
            self.far_count += int(new_far) - int(old_far)
            self._far_flags[e][t] = new_far
            episode = self.episodes[e]
            episode.state_values[t] = value
            episode.importance_weights[t] = rho
            episode.kl_divergences[t] = kl
        self._flat_cache = None

    def update_flat_properties(
        self,
        flat_indices: np.ndarray,
        *,
        values: np.ndarray,
        importance_weights: np.ndarray,
        kl_divergences: np.ndarray,
        cmax: float,
        cinv: float,
    ) -> None:
        cache = self._ensure_flat_cache()
        indices = np.asarray(flat_indices, dtype=np.int64)
        # np.unique returns sorted unique indices. Select the final occurrence
        # from the minibatch, matching repeated identical current properties.
        reversed_indices = indices[::-1]
        unique, first_reversed = np.unique(reversed_indices, return_index=True)
        source = len(indices) - 1 - first_reversed
        new_rho = np.asarray(importance_weights, dtype=np.float64)[source]
        old_far = cache["far_flags"][unique].astype(bool)
        new_far = np.logical_or(new_rho > cmax, new_rho < cinv)
        self.far_count += int(np.count_nonzero(new_far)) - int(
            np.count_nonzero(old_far)
        )
        cache["far_flags"][unique] = new_far
        cache["state_values"][unique] = np.asarray(values, dtype=np.float64)[source]
        cache["importance_weights"][unique] = new_rho
        cache["kl_divergences"][unique] = np.asarray(
            kl_divergences, dtype=np.float64
        )[source]

    def far_policy_fraction(self) -> float:
        return self.far_count / max(1, self.total_transitions)

    def recompute_returns(
        self, *, gamma: float, retrace_lambda: float
    ) -> None:
        self._sync_flat_dynamic_to_episodes()
        for episode in self.episodes:
            episode.return_estimates[:] = compute_retrace(
                self.scale_rewards(episode.rewards),
                episode.state_values,
                episode.importance_weights,
                terminal=episode.terminal,
                gamma=gamma,
                retrace_lambda=retrace_lambda,
            )
        if self._flat_cache is not None:
            self._flat_cache["return_estimates"] = np.concatenate(
                [episode.return_estimates[:-1] for episode in self.episodes], axis=0
            )

    @staticmethod
    def _updated_mean_stdev(
        samples: np.ndarray,
        old_mean: np.ndarray | float,
        old_stdev: np.ndarray | float,
        learning_rate: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(samples, dtype=np.float64)
        delta = values - old_mean
        axes: int | tuple[int, ...]
        axes = 0
        mean_delta = np.mean(delta, axis=axes)
        mean_delta2 = np.mean(delta * delta, axis=axes)
        new_mean = old_mean + learning_rate * mean_delta
        variance = mean_delta2 - mean_delta * mean_delta * (
            2.0 * learning_rate - learning_rate * learning_rate
        )
        variance = np.maximum(variance, SMARTIES_NN_EPS)
        new_stdev = old_stdev + learning_rate * (
            np.sqrt(variance) - old_stdev
        )
        return np.asarray(new_mean), np.asarray(new_stdev)

    def update_statistics(self, learning_rate: float) -> None:
        if not self.episodes:
            raise RuntimeError("cannot update statistics from empty replay")
        states = np.concatenate(
            [episode.observations[:-1] for episode in self.episodes], axis=0
        ).astype(np.float64)
        rewards = np.concatenate(
            [episode.rewards for episode in self.episodes], axis=0
        ).astype(np.float64)
        state_mean, state_stdev = self._updated_mean_stdev(
            states, self.state_mean, self.state_stdev, float(learning_rate)
        )
        reward_mean, reward_stdev = self._updated_mean_stdev(
            rewards,
            np.asarray(self.reward_mean),
            np.asarray(self.reward_stdev),
            float(learning_rate),
        )
        self.state_mean = np.asarray(state_mean, dtype=np.float64)
        self.state_stdev = np.asarray(state_stdev, dtype=np.float64)
        self.reward_mean = float(reward_mean)
        self.reward_stdev = float(reward_stdev)
        self.initialized_statistics = True

    def recompute_far_flags(self, *, cmax: float, cinv: float) -> None:
        self._sync_flat_dynamic_to_episodes()
        self.far_count = 0
        for index, episode in enumerate(self.episodes):
            flags = np.logical_or(
                episode.importance_weights[:-1] > cmax,
                episode.importance_weights[:-1] < cinv,
            )
            self._far_flags[index] = flags
            self.far_count += int(np.count_nonzero(flags))
        if self._flat_cache is not None:
            self._flat_cache["far_flags"] = np.concatenate(
                self._far_flags, axis=0
            )

    def evict_oldest_like_smarties(self) -> int:
        """Apply the source's conservative complete-episode capacity rule."""
        # Memory processing calls the removal gate after every gradient step.
        # Avoid copying the complete flat cache back into episode objects when
        # the conservative source condition cannot remove anything.
        if not self.episodes or (
            self.total_transitions - (self.episodes[0].transitions + 1)
            <= self.maximum_transitions
        ):
            return 0
        self._sync_flat_dynamic_to_episodes()
        removed = 0
        while self.episodes and (
            self.total_transitions - (self.episodes[0].transitions + 1)
            > self.maximum_transitions
        ):
            episode = self.episodes.pop(0)
            flags = self._far_flags.pop(0)
            self.total_transitions -= episode.transitions
            self.far_count -= int(np.count_nonzero(flags))
            removed += 1
            self._map_dirty = True
        if removed:
            self._flat_cache = None
        return removed


def make_vracer_episode(
    *,
    observations: Sequence[np.ndarray],
    latent_actions: Sequence[np.ndarray],
    behavior_means: Sequence[np.ndarray],
    behavior_stdevs: Sequence[np.ndarray],
    rewards: Sequence[float],
    state_values: Sequence[float],
    terminal: bool,
    episode_id: int,
    reward_mean: float,
    reward_stdev: float,
    gamma: float,
    retrace_lambda: float,
) -> VRACEREpisode:
    observations_array = np.asarray(observations, dtype=np.float32)
    latent_array = np.asarray(latent_actions, dtype=np.float64)
    mean_array = np.asarray(behavior_means, dtype=np.float64)
    stdev_array = np.asarray(behavior_stdevs, dtype=np.float64)
    rewards_array = np.asarray(rewards, dtype=np.float32)
    values_array = np.asarray(state_values, dtype=np.float64)
    n = rewards_array.shape[0]
    rhos = np.ones(n + 1, dtype=np.float32)
    rhos[-1] = 0.0
    returns = compute_retrace(
        (rewards_array.astype(np.float64) - reward_mean) / reward_stdev,
        values_array,
        rhos,
        terminal=terminal,
        gamma=gamma,
        retrace_lambda=retrace_lambda,
    )
    episode = VRACEREpisode(
        observations=observations_array,
        latent_actions=latent_array,
        behavior_means=mean_array,
        behavior_stdevs=stdev_array,
        rewards=rewards_array,
        state_values=values_array,
        return_estimates=returns,
        importance_weights=rhos,
        kl_divergences=np.zeros(n + 1, dtype=np.float32),
        terminal=bool(terminal),
        episode_id=int(episode_id),
    )
    episode.validate()
    return episode


def prepare_one_gradient_update(
    *,
    network: SmartiesVRACERNetwork,
    optimizer: SmartiesAdamAscent,
    replay: SmartiesEpisodeReplay,
    rng: np.random.Generator,
    device: torch.device,
    batch_size: int,
    beta: float,
    cmax: float,
    cinv: float,
    collect_metrics: bool = False,
) -> Optional[dict[str, float]]:
    """Prepare one source-ordered V-RACER update on CPU or CUDA.

    The caller applies ``optimizer.step()`` only after completing any replay
    maintenance required by its training loop. This separation mirrors the
    ordering in Smarties: compute the minibatch gradient, process the memory,
    then apply the already prepared update.
    """
    indices = replay.sample_flat_indices(batch_size, rng)
    batch = replay.gather_flat(indices)
    standardized = replay.standardize(batch["observations"])
    host_batch = np.concatenate(
        (
            standardized,
            batch["latent_actions"],
            batch["behavior_means"],
            batch["behavior_stdevs"],
            batch["return_estimates"][:, None],
        ),
        axis=1,
    )
    device_batch = torch.as_tensor(host_batch, device=device, dtype=torch.float64)
    observation_dim = standardized.shape[1]
    observation = device_batch[:, :observation_dim]
    latent_action = device_batch[:, observation_dim : observation_dim + 1]
    behavior_mean = device_batch[:, observation_dim + 1 : observation_dim + 2]
    behavior_stdev = device_batch[:, observation_dim + 2 : observation_dim + 3]
    returns = device_batch[:, observation_dim + 3]

    network_value, mean = network(observation)
    raw_stdev = network.stdev_raw.unsqueeze(0).expand_as(mean)
    terms = vracer_batch_output_gradients(
        network_value,
        mean,
        network.stdev_raw,
        latent_action,
        behavior_mean,
        behavior_stdev,
        returns,
        beta=beta,
        cmax=cmax,
        cinv=cinv,
    )
    optimizer.zero_grad()
    torch.autograd.backward(
        (network_value, mean, raw_stdev),
        (
            terms.value_output_gradient,
            terms.mean_output_gradient,
            terms.stdev_raw_output_gradient,
        ),
    )
    parameters = list(network.parameters())
    if any(parameter.grad is None for parameter in parameters):
        raise FloatingPointError("missing V-RACER parameter gradient")
    gradients = [parameter.grad for parameter in parameters]
    if device.type == "cuda":
        found_nonfinite = torch.zeros(1, device=device, dtype=torch.float32)
        unit_scale = torch.ones(1, device=device, dtype=torch.float32)
        torch._amp_foreach_non_finite_check_and_unscale_(
            gradients, found_nonfinite, unit_scale
        )
        gradient_finite = found_nonfinite == 0.0
    else:
        gradient_finite = torch.stack(
            [torch.isfinite(gradient).all() for gradient in gradients]
        ).all()

    dynamic = torch.stack(
        (terms.value, terms.importance_weight, terms.kl_divergence), dim=-1
    )
    packed_parts = [
        dynamic.reshape(-1),
        gradient_finite.to(dtype=torch.float64).reshape(1),
    ]
    if collect_metrics:
        packed_parts.append(
            torch.stack(
                (
                    torch.mean(torch.abs(terms.advantage)),
                    torch.mean(terms.importance_weight),
                    torch.mean(terms.kl_divergence),
                    torch.mean(terms.far_policy.to(torch.float64)),
                    network.policy_stdev()[0],
                )
            )
        )
    packed_host = torch.cat(packed_parts).detach().cpu().numpy()
    dynamic_count = int(batch_size) * 3
    if packed_host[dynamic_count] != 1.0:
        raise FloatingPointError("non-finite V-RACER parameter gradient")
    dynamic_host = packed_host[:dynamic_count].reshape(int(batch_size), 3)
    replay.update_flat_properties(
        indices,
        values=dynamic_host[:, 0],
        importance_weights=dynamic_host[:, 1],
        kl_divergences=dynamic_host[:, 2],
        cmax=cmax,
        cinv=cinv,
    )
    if not collect_metrics:
        return None
    metric_values = packed_host[dynamic_count + 1 : dynamic_count + 6]
    return {
        "mean_abs_advantage": float(metric_values[0]),
        "mean_rho": float(metric_values[1]),
        "mean_kl": float(metric_values[2]),
        "batch_far_fraction": float(metric_values[3]),
        "stdev": float(metric_values[4]),
    }
