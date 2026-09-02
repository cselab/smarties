# PyTorch/CUDA V-RACER reference implementation

This directory contains a source-guided PyTorch implementation of the
continuous-action V-RACER path in Smarties. It runs the policy/value network,
explicit output-gradient backpropagation and parameter update on either a CPU
or a CUDA device. Complete-episode replay bookkeeping and Retrace target
maintenance remain in NumPy on the host.

This is an **experimental reference implementation**, not a drop-in backend
for `smarties::Engine` and not a bitwise reproduction of a compiled Smarties
training run. Its purpose is to make the CUDA translation reviewable and to
provide fixed numerical parity tests while integration choices are discussed.

## Provenance and license

The implementation was written from, and should be read alongside, the
Smarties C++ sources at commit
`34c53d1ef03a324b20b418eaac6343ba44b6c966`:

- `source/smarties/Learners/RACER_train.cpp`: V-RACER output gradients and
  ReF-ER acceptance;
- `source/smarties/ReplayMemory/MemoryProcessing.cpp`: Retrace, replay
  processing and the adaptive ReF-ER coefficient;
- `source/smarties/Math/Continuous_policy.h`: bounded latent Gaussian,
  importance ratio, KL and their gradients;
- `source/smarties/Network/Optimizer.cpp`: the Smarties Adam variant;
- `source/smarties/Network/Builder.cpp`: residual-network topology;
- `source/smarties/Settings/Bund.h` and `HyperParameters.h`: compile-time
  choices and defaults used by this profile.

Those source files are byte-identical to the Smarties snapshot distributed in
the public Code Ocean capsule accompanying Jiao et al. (2025). The capsule has
no `.git` metadata, so the byte hashes and the upstream commit are both
recorded in `SOURCE_MAP.md`.

The repository is distributed under the root MIT license. The original
Smarties copyright notice and the 2026 modification notice are retained in
the new source files.

Please cite the algorithm and original implementation:

> Guido Novati and Petros Koumoutsakos. “Remember and Forget for Experience
> Replay.” Proceedings of the 36th International Conference on Machine
> Learning, 2019. https://proceedings.mlr.press/v97/novati19a.html

The motivating public reproduction profile is documented by:

> Yusheng Jiao et al. “Sensing flow gradients is necessary for learning
> autonomous underwater navigation.” Nature Communications 16, 3044 (2025).
> https://doi.org/10.1038/s41467-025-58125-6

## What is implemented

- Smarties value transform and inverse;
- cheap-softplus global action standard deviation;
- bounded latent Gaussian policy with a `tanh` environment action;
- importance ratios, opposite-direction KL and ReF-ER Rules 1 and 2;
- terminal and time-limit-truncated Retrace;
- complete-episode FIFO replay with Smarties' conservative eviction rule;
- the two-layer parametric residual network used by the pinned profile;
- explicit V-RACER output gradients and the Smarties Adam variant;
- a source-ordered one-minibatch update supporting CPU and CUDA.

The current profile is float64 and continuous-action only. It does not yet
implement the Smarties MPI/distributed execution model, recurrent policies,
arbitrary network builders, checkpoint interchange with C++, or the complete
`smarties::Engine` API.

## Validation status

The included tests compare scalar transforms, a fixed V-RACER minibatch,
terminal/truncated Retrace, ReF-ER beta and one optimizer update against an
independent C++ oracle. They also compare a complete one-minibatch CPU and CUDA
update, including replay-property changes, within `atol=1e-10` and
`rtol=1e-9` when CUDA is available.

These tests establish formula-level and one-update numerical parity for the
pinned profile. They do **not** establish identical random trajectories,
bitwise checkpoint compatibility, general benchmark equivalence, or a full
published-result reproduction. An end-to-end 5,000,000-transition positive
control is still running outside this contribution and will be reported
separately rather than retroactively changing these tests.

## Run the tests

Python 3.10+, a C++17 compiler, NumPy, PyTorch and pytest are required.

```bash
python -m pip install -r pytools/vracer_torch/requirements-test.txt
python -m pytest -q pytools/vracer_torch/tests/test_vracer.py
```

CUDA tests are skipped by returning early when PyTorch cannot see a CUDA
device; all C++-oracle and CPU tests still run.
