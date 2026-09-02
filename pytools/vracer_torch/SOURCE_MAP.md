# Source map and validation boundary

The PyTorch implementation is a source-guided translation of a precisely
pinned continuous-action Smarties V-RACER profile. This file records the
source identity so that later changes can be audited without relying on a
mutable branch name.

## Upstream identity

- Repository: https://github.com/cselab/smarties
- Commit: `34c53d1ef03a324b20b418eaac6343ba44b6c966`
- Root license: MIT, copyright (c) 2018 ETH Zurich
- Algorithm paper: https://proceedings.mlr.press/v97/novati19a.html

## Byte-identical capsule/source files

The public Jiao Code Ocean capsule has no `.git` directory. Each relevant
capsule file nevertheless matches the file at the pinned upstream commit:

| Smarties source path | SHA-256 |
| --- | --- |
| `source/smarties/Learners/RACER_train.cpp` | `07c7dcee533322434624aa88710f05c53b63b3ca1fb6e9057f6a9e86dc11d44b` |
| `source/smarties/ReplayMemory/MemoryProcessing.cpp` | `ac714f7230b309a9ba298778c543b7640d246003126776386f627e0933c5b989` |
| `source/smarties/Math/Continuous_policy.h` | `1f3f8672e85d9edfc05cec634912fae5d5be44b26fd4308f9fba8e78579bebc2` |
| `source/smarties/Network/Optimizer.cpp` | `cffa9fb5aa8a0345ce83f6ad6b985db1306e81aca65fe84ac366775b9f72d6ce` |
| `source/smarties/Network/Builder.cpp` | `dc2ee1ec62a7e2811782b149514beb185086b3f41a18ca9f73c9f9931394e4ca` |
| `source/smarties/Settings/Bund.h` | `ba3bdd256b1345cb87f3104cc195abf55eede59cabacca69a1e72996219b40ca` |
| `source/smarties/Settings/HyperParameters.h` | `483fe1aa9add937362c5a32f391415295ff58db2d1678db27bd6e4d9bc58004d` |

The capsule code record is https://doi.org/10.24433/CO.7749998.v1 and the
associated article is https://doi.org/10.1038/s41467-025-58125-6.

## Translation versus direct copying

`vracer.py` is Python/PyTorch code written for this contribution; it is not a
mechanical language conversion and contains CUDA-specific batching and fused
finite checks absent from the C++ implementation. Mathematical expressions,
update ordering, numerical constants, network topology and replay semantics
were translated from the files above. The standalone C++ test oracle is a
minimal transcription of selected expressions and is retained under the same
MIT terms.

## Evidence boundary

The committed tests cover formula fixtures and one complete CPU/CUDA update.
They do not claim that the reference module exposes all Smarties features or
that independent stochastic training jobs produce identical checkpoints.
