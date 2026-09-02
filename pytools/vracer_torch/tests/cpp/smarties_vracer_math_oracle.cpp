// SPDX-License-Identifier: MIT
// Copyright (c) 2018 ETH Zurich
// Copyright (c) 2026 Liu Haobo
// Independent scalar oracle transcribed from the pinned Smarties C++ sources.
// It is intentionally standalone so the CUDA port can be checked without
// linking the MPI learner or reusing PyTorch expressions.

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double LATENT_MAX = 8.31776613503286;
constexpr double NN_EPS = 1.1920928955078125e-7;

double value_to_net(const double x) {
  if (x > 0) return 1e-2 * x + std::sqrt(1 + x) - 1;
  return 1e-2 * x - std::sqrt(1 - x) + 1;
}

double net_to_value(const double x) {
  if (x > 0) return 100 * (x + 51) - 100 * std::sqrt(2601 + 100 * x);
  return 100 * (x - 51) + 100 * std::sqrt(2601 - 100 * x);
}

double value_diff(const double x) {
  if (x > 0) return 100 - 5000 / std::sqrt(2601 + 100 * x);
  return 100 - 5000 / std::sqrt(2601 - 100 * x);
}

double pos(const double x) { return (x + std::sqrt(1 + x * x)) / 2; }
double pos_inv(const double x) { return (x * x - .25) / x; }
double pos_diff(const double x) { return (1 + x / std::sqrt(1 + x * x)) / 2; }

double clipped_mean(const double x) {
  return std::max(-LATENT_MAX, std::min(LATENT_MAX, x));
}

double logp(const double a, const double mean, const double stdev) {
  const double u = (a - mean) / stdev;
  return -.5 * u * u - std::log(stdev) - .5 * std::log(2 * M_PI);
}

void array(const std::string& key, const std::vector<double>& values,
           const bool comma = true) {
  std::cout << "  \"" << key << "\": [";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << values[i];
  }
  std::cout << "]" << (comma ? "," : "") << "\n";
}

}  // namespace

int main() {
  std::cout << std::setprecision(17);
  std::cout << "{\n";

  const std::vector<double> raw_values{-100, -1, 0, 1, 100};
  std::vector<double> transformed, inverted, derivatives;
  for (const double x : raw_values) {
    const double y = value_to_net(x);
    transformed.push_back(y);
    inverted.push_back(net_to_value(y));
    derivatives.push_back(value_diff(y));
  }
  array("value_transformed", transformed);
  array("value_roundtrip", inverted);
  array("value_derivative_at_transformed", derivatives);

  const std::vector<double> soft_raw{-2, -.2, 0, .7, 3};
  std::vector<double> soft, soft_roundtrip, soft_derivative;
  for (const double x : soft_raw) {
    const double y = pos(x);
    soft.push_back(y);
    soft_roundtrip.push_back(pos_inv(y));
    soft_derivative.push_back(pos_diff(x));
  }
  array("softplus", soft);
  array("softplus_roundtrip", soft_roundtrip);
  array("softplus_derivative", soft_derivative);

  const std::vector<double> vnet{-.2, .1, 1, -1.5};
  const std::vector<double> mean{-.3, .2, 9, -9};
  const std::vector<double> action{-.1, .1, 8, -8};
  const std::vector<double> mu_mean{-.25, .4, 7, -8};
  const std::vector<double> mu_stdev{.5, .3, .6, .8};
  const std::vector<double> qret{1, -2, 5, -4};
  const double sigma_raw = pos_inv(std::sqrt(.2));
  const double sigma = pos(sigma_raw);
  const double dsigma = pos_diff(sigma_raw);
  const double beta = .35, cmax = 1.7, cinv = 1 / cmax;
  std::vector<double> values, advantages, rhos, kls, fars;
  std::vector<double> value_grads, mean_grads, sigma_grads;
  for (std::size_t i = 0; i < vnet.size(); ++i) {
    const double value = net_to_value(vnet[i]);
    const double advantage = qret[i] - value;
    double log_rho = logp(action[i], clipped_mean(mean[i]), sigma)
                   - logp(action[i], mu_mean[i], mu_stdev[i]);
    log_rho = std::max(-7., std::min(7., log_rho));
    const double rho = std::exp(log_rho);
    const bool far = rho > cmax || rho < cinv;
    const double accepted = far ? 0. : 1.;
    const double variance_ratio = std::pow(sigma / mu_stdev[i], 2);
    const double squared_mean = std::pow((mean[i] - mu_mean[i]) / mu_stdev[i], 2);
    const double kl = (variance_ratio - 1 + squared_mean - std::log(variance_ratio)) / 2;

    const double dlog_mean = (action[i] - mean[i]) / (sigma * sigma);
    const double u = (action[i] - clipped_mean(mean[i])) / sigma;
    const double dlog_sigma = (u * u - 1) / sigma;
    const double policy_coef = accepted * advantage * std::min(cmax, rho);
    double policy_mean = beta * policy_coef * dlog_mean;
    if ((mean[i] >= LATENT_MAX && policy_coef * dlog_mean > 0) ||
        (mean[i] <= -LATENT_MAX && policy_coef * dlog_mean < 0)) {
      policy_mean = 0;
    }
    const double inv_mu_var = 1 / (mu_stdev[i] * mu_stdev[i]);
    const double dkl_mean = (mean[i] - mu_mean[i]) * inv_mu_var;
    const double dkl_sigma = (inv_mu_var - 1 / (sigma * sigma)) * sigma;

    values.push_back(value);
    advantages.push_back(advantage);
    rhos.push_back(rho);
    kls.push_back(kl);
    fars.push_back(far ? 1. : 0.);
    value_grads.push_back(accepted * beta * std::min(1., rho) * advantage * value_diff(vnet[i]));
    mean_grads.push_back(policy_mean - (1 - beta) * dkl_mean);
    sigma_grads.push_back(beta * policy_coef * dlog_sigma * dsigma
                        - (1 - beta) * dkl_sigma * dsigma);
  }
  array("batch_value", values);
  array("batch_advantage", advantages);
  array("batch_rho", rhos);
  array("batch_kl", kls);
  array("batch_far", fars);
  array("batch_value_gradient", value_grads);
  array("batch_mean_gradient", mean_grads);
  array("batch_sigma_raw_gradient", sigma_grads);

  const std::vector<double> rewards{.5, -1., 2.};
  const std::vector<double> state_values{.2, .4, -.3, .7};
  const std::vector<double> impw{1., .8, 2., 0.};
  auto retrace = [&](const bool terminal) {
    std::vector<double> ret(4, 0.);
    ret[3] = terminal ? 0. : state_values[3];
    for (int t = 2; t >= 0; --t) {
      ret[t] = rewards[t] + .995 * (state_values[t + 1]
             + std::min(1., impw[t + 1]) * (ret[t + 1] - state_values[t + 1]));
    }
    return ret;
  };
  array("retrace_terminal", retrace(true));
  array("retrace_truncated", retrace(false));

  const double learn_refer = .1 * 256. / 43347.;
  const double beta0 = 1e-4;
  const double beta_decrease = (1 - std::min(learn_refer, beta0)) * beta0;
  const double beta_increase = (1 - std::min(learn_refer, beta0)) * beta0
                             + std::min(learn_refer, 1 - beta0);
  array("refer_beta", {beta_decrease, beta_increase});

  const std::vector<double> parameters{.4, -.8, 1.2};
  const std::vector<double> gradients{2., -3., .5};
  std::vector<double> adam_after;
  const double learning_rate = 1e-4 / (1 + 5e-7);
  const double corrected = learning_rate * std::sqrt(1 - .999) / (1 - .9);
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const double dw = gradients[i] / 4.;
    const double m1 = .1 * dw;
    double m2 = .001 * dw * dw;
    m2 = std::max(m2, m1 * m1);
    const double numerator = .9 * m1 + .1 * dw;
    const double normalized = numerator / (NN_EPS + std::sqrt(m2));
    const double penalty = -NN_EPS * parameters[i];
    adam_after.push_back(parameters[i] + corrected * (normalized + penalty));
  }
  array("adam_after_one_ascent_step", adam_after, false);
  std::cout << "}\n";
  return 0;
}
