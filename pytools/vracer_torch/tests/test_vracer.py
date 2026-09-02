# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Liu Haobo

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vracer import (  # noqa: E402
    SMARTIES_NN_EPS,
    SmartiesAdamAscent,
    SmartiesEpisodeReplay,
    SmartiesVRACERNetwork,
    cheap_softplus,
    cheap_softplus_derivative,
    cheap_softplus_inverse,
    compute_retrace,
    network_to_value,
    network_to_value_derivative,
    prepare_one_gradient_update,
    make_vracer_episode,
    update_refer_beta,
    value_to_network,
    vracer_batch_output_gradients,
)


def _oracle() -> dict[str, list[float]]:
    source = ROOT / "tests/cpp/smarties_vracer_math_oracle.cpp"
    with tempfile.TemporaryDirectory(prefix="vracer_oracle_") as tmp:
        binary = pathlib.Path(tmp) / "oracle"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", str(source), "-o", str(binary)],
            check=True,
        )
        output = subprocess.check_output([str(binary)], text=True)
    return json.loads(output)


def _assert_close(actual: torch.Tensor | np.ndarray, expected: list[float]) -> None:
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        atol=1e-10,
        rtol=1e-9,
    )


def test_scalar_transforms_match_cpp_oracle() -> None:
    oracle = _oracle()
    values = torch.tensor([-100.0, -1.0, 0.0, 1.0, 100.0], dtype=torch.float64)
    transformed = value_to_network(values)
    _assert_close(transformed, oracle["value_transformed"])
    _assert_close(network_to_value(transformed), oracle["value_roundtrip"])
    _assert_close(
        network_to_value_derivative(transformed),
        oracle["value_derivative_at_transformed"],
    )

    raw = torch.tensor([-2.0, -0.2, 0.0, 0.7, 3.0], dtype=torch.float64)
    positive = cheap_softplus(raw)
    _assert_close(positive, oracle["softplus"])
    _assert_close(cheap_softplus_inverse(positive), oracle["softplus_roundtrip"])
    _assert_close(cheap_softplus_derivative(raw), oracle["softplus_derivative"])


def test_vracer_fixed_batch_matches_cpp_oracle() -> None:
    oracle = _oracle()
    vnet = torch.tensor([-0.2, 0.1, 1.0, -1.5], dtype=torch.float64)
    mean = torch.tensor([[-0.3], [0.2], [9.0], [-9.0]], dtype=torch.float64)
    action = torch.tensor([[-0.1], [0.1], [8.0], [-8.0]], dtype=torch.float64)
    behavior_mean = torch.tensor([[-0.25], [0.4], [7.0], [-8.0]], dtype=torch.float64)
    behavior_stdev = torch.tensor([[0.5], [0.3], [0.6], [0.8]], dtype=torch.float64)
    qret = torch.tensor([1.0, -2.0, 5.0, -4.0], dtype=torch.float64)
    initial_stdev = torch.tensor([math.sqrt(0.2)], dtype=torch.float64)
    raw_stdev = cheap_softplus_inverse(initial_stdev)
    terms = vracer_batch_output_gradients(
        vnet,
        mean,
        raw_stdev,
        action,
        behavior_mean,
        behavior_stdev,
        qret,
        beta=0.35,
        cmax=1.7,
        cinv=1.0 / 1.7,
    )
    _assert_close(terms.value, oracle["batch_value"])
    _assert_close(terms.advantage, oracle["batch_advantage"])
    _assert_close(terms.importance_weight, oracle["batch_rho"])
    _assert_close(terms.kl_divergence, oracle["batch_kl"])
    _assert_close(terms.far_policy.to(torch.float64), oracle["batch_far"])
    _assert_close(terms.value_output_gradient, oracle["batch_value_gradient"])
    _assert_close(terms.mean_output_gradient[:, 0], oracle["batch_mean_gradient"])
    _assert_close(
        terms.stdev_raw_output_gradient[:, 0],
        oracle["batch_sigma_raw_gradient"],
    )


def test_retrace_and_refer_beta_match_cpp_oracle() -> None:
    oracle = _oracle()
    rewards = np.array([0.5, -1.0, 2.0])
    values = np.array([0.2, 0.4, -0.3, 0.7])
    rhos = np.array([1.0, 0.8, 2.0, 0.0])
    terminal = compute_retrace(
        rewards,
        values,
        rhos,
        terminal=True,
        gamma=0.995,
        retrace_lambda=1.0,
    )
    truncated = compute_retrace(
        rewards,
        values,
        rhos,
        terminal=False,
        gamma=0.995,
        retrace_lambda=1.0,
    )
    _assert_close(terminal, oracle["retrace_terminal"])
    _assert_close(truncated, oracle["retrace_truncated"])

    decreased = update_refer_beta(
        1e-4,
        0.11,
        penal_tolerance=0.1,
        batch_size=256,
        maximum_replay_size=43347,
        stored_transitions=43347,
    )
    increased = update_refer_beta(
        1e-4,
        0.09,
        penal_tolerance=0.1,
        batch_size=256,
        maximum_replay_size=43347,
        stored_transitions=43347,
    )
    _assert_close(np.array([decreased, increased]), oracle["refer_beta"])


def test_smarties_adam_one_step_matches_cpp_oracle() -> None:
    oracle = _oracle()
    parameter = torch.nn.Parameter(
        torch.tensor([0.4, -0.8, 1.2], dtype=torch.float64)
    )
    parameter.grad = torch.tensor([2.0, -3.0, 0.5], dtype=torch.float64)
    optimizer = SmartiesAdamAscent(
        [parameter],
        learning_rate=1e-4,
        batch_size=4,
        weight_decay=SMARTIES_NN_EPS,
        anneal_rate=5e-7,
    )
    optimizer.step()
    _assert_close(parameter.detach(), oracle["adam_after_one_ascent_step"])


def test_smarties_adam_foreach_matches_scalar_reference() -> None:
    first = torch.nn.Parameter(
        torch.tensor([[0.4, -0.8], [1.2, -0.3]], dtype=torch.float64)
    )
    second = torch.nn.Parameter(
        torch.tensor([0.15, -0.25, 0.9], dtype=torch.float64)
    )
    parameters = [first, second]
    gradients = [
        torch.tensor([[2.0, -3.0], [0.5, 0.7]], dtype=torch.float64),
        torch.tensor([-0.4, 1.3, -2.1], dtype=torch.float64),
    ]
    expected_parameters = [parameter.detach().clone() for parameter in parameters]
    expected_first = [torch.zeros_like(parameter) for parameter in parameters]
    expected_second = [torch.zeros_like(parameter) for parameter in parameters]
    learning_rate = 1.0e-4
    batch_size = 4
    beta1 = 0.9
    beta2 = 0.999
    weight_decay = SMARTIES_NN_EPS
    anneal_rate = 5.0e-7
    corrected_lr = (
        learning_rate
        / (1.0 + anneal_rate)
        * math.sqrt(1.0 - beta2)
        / (1.0 - beta1)
    )
    for index, gradient_sum in enumerate(gradients):
        gradient = gradient_sum / batch_size
        expected_first[index] = beta1 * expected_first[index] + (1.0 - beta1) * gradient
        expected_second[index] = beta2 * expected_second[index] + (1.0 - beta2) * gradient**2
        expected_second[index] = torch.maximum(
            expected_second[index], expected_first[index] ** 2
        )
        numerator = beta1 * expected_first[index] + (1.0 - beta1) * gradient
        normalized = numerator / (
            SMARTIES_NN_EPS + torch.sqrt(expected_second[index])
        )
        expected_parameters[index] += corrected_lr * (
            normalized - weight_decay * expected_parameters[index]
        )

    for parameter, gradient in zip(parameters, gradients):
        parameter.grad = gradient.clone()
    optimizer = SmartiesAdamAscent(
        parameters,
        learning_rate=learning_rate,
        batch_size=batch_size,
        weight_decay=weight_decay,
        anneal_rate=anneal_rate,
    )
    optimizer.step()
    for actual, expected in zip(parameters, expected_parameters):
        torch.testing.assert_close(actual, expected, atol=1e-15, rtol=1e-14)


def test_network_topology_and_explicit_output_backward_cpu() -> None:
    torch.manual_seed(81)
    network = SmartiesVRACERNetwork(
        input_dim=6,
        device="cpu",
        dtype=torch.float64,
    )
    observation = torch.linspace(-1.0, 1.0, 24, dtype=torch.float64).reshape(4, 6)
    vnet, mean = network(observation)
    assert vnet.shape == (4,)
    assert mean.shape == (4, 1)
    np.testing.assert_allclose(
        network.residual_weight.detach().numpy(), np.ones(128), atol=0, rtol=0
    )
    np.testing.assert_allclose(
        network.residual_bias.detach().numpy(), np.zeros(128), atol=0, rtol=0
    )

    raw = network.stdev_raw.unsqueeze(0).expand_as(mean)
    torch.autograd.backward(
        (vnet, mean, raw),
        (
            torch.tensor([0.2, -0.1, 0.3, -0.4], dtype=torch.float64),
            torch.tensor([[0.5], [0.1], [-0.2], [0.3]], dtype=torch.float64),
            torch.tensor([[0.7], [-0.4], [0.2], [0.1]], dtype=torch.float64),
        ),
    )
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in network.parameters()
    )
    assert math.isclose(float(network.stdev_raw.grad), 0.6, abs_tol=1e-12)


def test_cuda_matches_cpu_when_available() -> None:
    if not torch.cuda.is_available():
        return
    torch.manual_seed(93)
    cpu = SmartiesVRACERNetwork(6, device="cpu", dtype=torch.float64)
    gpu = SmartiesVRACERNetwork(6, device="cuda:0", dtype=torch.float64)
    gpu.load_state_dict(cpu.state_dict())
    observation = torch.randn(32, 6, dtype=torch.float64)
    cpu_v, cpu_mean = cpu(observation)
    gpu_v, gpu_mean = gpu(observation.cuda())
    np.testing.assert_allclose(
        gpu_v.detach().cpu().numpy(), cpu_v.detach().numpy(), atol=1e-10, rtol=1e-9
    )
    np.testing.assert_allclose(
        gpu_mean.detach().cpu().numpy(),
        cpu_mean.detach().numpy(),
        atol=1e-10,
        rtol=1e-9,
    )


def _episode(
    episode_id: int, length: int, terminal: bool, shift: float = 0.0
):
    observations = [
        np.array([shift + i, 2.0 * (shift + i)], dtype=np.float32)
        for i in range(length + 1)
    ]
    return make_vracer_episode(
        observations=observations,
        latent_actions=[np.array([0.1 * i]) for i in range(length)],
        behavior_means=[np.array([0.05 * i]) for i in range(length)],
        behavior_stdevs=[np.array([0.4]) for _ in range(length)],
        rewards=[float(i + 1) for i in range(length)],
        state_values=[0.2 * i for i in range(length + 1)],
        terminal=terminal,
        episode_id=episode_id,
        reward_mean=0.0,
        reward_stdev=1.0,
        gamma=0.995,
        retrace_lambda=1.0,
    )


def test_complete_episode_replay_sampling_stats_and_eviction() -> None:
    replay = SmartiesEpisodeReplay(maximum_transitions=5, observation_dim=2)
    cmax, cinv = 1.7, 1.0 / 1.7
    first = _episode(1, 3, True)
    second = _episode(2, 4, False, shift=10.0)
    replay.add_episode(first, cmax=cmax, cinv=cinv)
    replay.add_episode(second, cmax=cmax, cinv=cinv)
    assert replay.total_transitions == 7
    # Source subtracts nsteps=N+1 before deciding, so a one-episode overshoot
    # is retained rather than splitting an episode.
    assert replay.evict_oldest_like_smarties() == 0

    replay.update_statistics(1.0)
    all_states = np.concatenate(
        [first.observations[:-1], second.observations[:-1]], axis=0
    )
    all_rewards = np.concatenate([first.rewards, second.rewards])
    np.testing.assert_allclose(replay.state_mean, np.mean(all_states, axis=0))
    np.testing.assert_allclose(replay.state_stdev, np.std(all_states, axis=0))
    expected_rewards = all_rewards.astype(np.float64)
    assert math.isclose(replay.reward_mean, float(np.mean(expected_rewards)))
    assert math.isclose(replay.reward_stdev, float(np.std(expected_rewards)))

    episode_index, step = replay.sample_indices(128, np.random.default_rng(3))
    gathered = replay.gather(episode_index, step)
    assert gathered["observations"].shape == (128, 2)
    assert gathered["latent_actions"].shape == (128, 1)

    flat = replay.sample_flat_indices(128, np.random.default_rng(3))
    gathered_flat = replay.gather_flat(flat)
    assert gathered_flat["observations"].shape == (128, 2)
    assert gathered_flat["return_estimates"].shape == (128,)

    replay.update_sampled_properties(
        np.array([0, 1]),
        np.array([0, 0]),
        values=np.array([1.0, 2.0]),
        importance_weights=np.array([2.0, 0.2]),
        kl_divergences=np.array([0.3, 0.4]),
        cmax=cmax,
        cinv=cinv,
    )
    assert replay.far_count == 2
    assert math.isclose(replay.far_policy_fraction(), 2.0 / 7.0)
    replay.recompute_far_flags(cmax=cmax, cinv=cinv)
    assert replay.far_count == 2
    replay.recompute_returns(gamma=0.995, retrace_lambda=1.0)
    assert all(np.isfinite(ep.return_estimates).all() for ep in replay.episodes)

    replay.update_flat_properties(
        np.array([0, 0, 4]),
        values=np.array([4.0, 5.0, 6.0]),
        importance_weights=np.array([1.0, 2.2, 1.1]),
        kl_divergences=np.array([0.1, 0.2, 0.3]),
        cmax=cmax,
        cinv=cinv,
    )
    assert replay.far_count >= 1


def test_noop_eviction_preserves_live_flat_cache() -> None:
    replay = SmartiesEpisodeReplay(maximum_transitions=100, observation_dim=2)
    replay.add_episode(_episode(1, 3, True), cmax=1.7, cinv=1.0 / 1.7)
    sampled = replay.sample_flat_indices(2, np.random.default_rng(11))
    replay.update_flat_properties(
        sampled,
        values=np.array([2.0, 3.0]),
        importance_weights=np.array([1.0, 1.1]),
        kl_divergences=np.array([0.2, 0.3]),
        cmax=1.7,
        cinv=1.0 / 1.7,
    )
    live_cache = replay._flat_cache
    assert live_cache is not None
    assert replay.evict_oldest_like_smarties() == 0
    assert replay._flat_cache is live_cache


def test_complete_update_cuda_matches_cpu_when_available() -> None:
    if not torch.cuda.is_available():
        return

    def make_replay() -> SmartiesEpisodeReplay:
        replay = SmartiesEpisodeReplay(maximum_transitions=100, observation_dim=2)
        replay.add_episode(
            _episode(17, 24, False, shift=-3.0), cmax=1.7, cinv=1.0 / 1.7
        )
        replay.update_statistics(1.0)
        replay.recompute_returns(gamma=0.995, retrace_lambda=1.0)
        return replay

    torch.manual_seed(210)
    cpu_network = SmartiesVRACERNetwork(2, device="cpu", dtype=torch.float64)
    gpu_network = SmartiesVRACERNetwork(2, device="cuda:0", dtype=torch.float64)
    gpu_network.load_state_dict(cpu_network.state_dict())
    cpu_optimizer = SmartiesAdamAscent(
        cpu_network.parameters(), learning_rate=1e-4, batch_size=16
    )
    gpu_optimizer = SmartiesAdamAscent(
        gpu_network.parameters(), learning_rate=1e-4, batch_size=16
    )
    cpu_replay = make_replay()
    gpu_replay = make_replay()

    cpu_metrics = prepare_one_gradient_update(
        network=cpu_network,
        optimizer=cpu_optimizer,
        replay=cpu_replay,
        rng=np.random.default_rng(71),
        device=torch.device("cpu"),
        batch_size=16,
        beta=0.35,
        cmax=1.7,
        cinv=1.0 / 1.7,
        collect_metrics=True,
    )
    gpu_metrics = prepare_one_gradient_update(
        network=gpu_network,
        optimizer=gpu_optimizer,
        replay=gpu_replay,
        rng=np.random.default_rng(71),
        device=torch.device("cuda:0"),
        batch_size=16,
        beta=0.35,
        cmax=1.7,
        cinv=1.0 / 1.7,
        collect_metrics=True,
    )
    cpu_optimizer.step()
    gpu_optimizer.step()

    assert cpu_metrics is not None and gpu_metrics is not None
    for key in cpu_metrics:
        assert math.isclose(cpu_metrics[key], gpu_metrics[key], rel_tol=1e-9, abs_tol=1e-10)
    for cpu_parameter, gpu_parameter in zip(
        cpu_network.parameters(), gpu_network.parameters()
    ):
        np.testing.assert_allclose(
            gpu_parameter.detach().cpu().numpy(),
            cpu_parameter.detach().numpy(),
            atol=1e-10,
            rtol=1e-9,
        )
    cpu_cache = cpu_replay._ensure_flat_cache()
    gpu_cache = gpu_replay._ensure_flat_cache()
    for name in ("state_values", "importance_weights", "kl_divergences", "far_flags"):
        np.testing.assert_allclose(gpu_cache[name], cpu_cache[name], atol=1e-10, rtol=1e-9)
    assert gpu_replay.far_count == cpu_replay.far_count
