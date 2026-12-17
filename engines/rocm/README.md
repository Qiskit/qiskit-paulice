# qiskit-paulice-rocm

A scoring engine for [qiskit-paulice](https://github.com/Qiskit/qiskit-paulice) that
scores candidate checks for `cost="gamma"` and `cost="LER"` on an AMD GPU. It is enabled
through [Coheriq](https://github.com/Qiskit/coheriq) under the name `rocm`.

## Supported devices

The kernels need a GPU with 64-wide wavefronts, such as the AMD Instinct accelerators.

- Validated on hardware: AMD Instinct MI355X (`gfx950`).
- Built and loaded without a device in CI: `gfx950` and `gfx942`.
- Other 64-wide targets can be compiled with `PAULICE_ROCM_ARCH`, but they are untested.

On a GPU with 32-wide wavefronts (for example an RDNA-based Radeon), on a GPU whose target
was not among the `PAULICE_ROCM_ARCH` targets it was built for, or with no GPU at all, the
engine opens no device, and qiskit-paulice warns and scores everything itself.

## Build and install

The engine is not published as a wheel. It builds from a qiskit-paulice checkout,
against `include/paulice_engine.h` from the same checkout, and is installed next to the
qiskit-paulice built from that checkout. It needs CMake 3.26 or later and a ROCm install
with the HIP runtime and rocPRIM. From the root of the checkout:

```sh
pip install .
pip install ./engines/rocm
```

`python -m build engines/rocm` builds the engine's sdist, which carries a copy of the
header and of the license, and then a wheel from that sdist.

| Variable | Default | Effect |
|---|---|---|
| `ROCM_PATH` | `/opt/rocm` | ROCm install to build against |
| `PAULICE_ROCM_ARCH` | `gfx950` | Comma-separated GPU targets to compile for |

qiskit-paulice refuses an engine built for another version of its engine ABI, so
after updating the checkout, rebuild both.

## Use

Enable the engine before the first call to `add_pauli_checks`, either with
`QISKIT_PAULICE_ENGINE=rocm` or in code:

```python
import coheriq
import qiskit_paulice

coheriq.enable_engine(qiskit_paulice, "rocm")
```

| Variable | Default | Effect |
|---|---|---|
| `QISKIT_PAULICE_ENGINE_DEVICE` | `0` | Index of the GPU to open. A value that is not an integer opens no device |
| `PAULICE_ROCM_PROFILE` | unset | `1` prints the time of each device stage to standard error |

## What qiskit-paulice scores itself

The engine returns the same costs as qiskit-paulice's built-in scoring, bit for bit, and
qiskit-paulice scores anything the engine cannot score that way itself. For every engine,
qiskit-paulice keeps `cost="gamma"` searches with layered or gate-wise noise models, or
with stabilizers.
This engine also declines work past limits of its own kernels, defined in
`src/paulice_rocm.h`:

| Limit | Value | In circuit terms | Why |
|---|---|---|---|
| `cost="gamma"` circuit width | 256 qubits | 256 qubits | Propagation keeps a row's X and Z words in registers, specialised on 1 to 4 words |
| `cost="LER"` error generators | 65535 | About 4,360 two-qubit gates with uniform depolarizing noise: 15 generators per gate, plus one per measured qubit with readout noise | The transpose uses the generator as its grid's y index |
| `cost="LER"` packed scoring row | 1024 words | About 16,000 two-qubit gates: a row holds `2 * ceil(wires / 64)` words, with two wires per two-qubit gate and one per measured qubit, plus one word per 64 check or logical rows | One wavefront holds a shot's accumulator in registers |
| `cost="LER"` draw memory | `min(generators, 4096)` bitsets of `ceil(shots / 64)` words in half the free device memory | 4096 bitsets of 100 million shots take 51 GB | The draw drops a generator's duplicate shots with one bitset per generator in flight; see `MIN_LANES` in `paulice_rocm_ler_sample_score` |

With uniform depolarizing noise the generator limit binds first. The row limit binds first
only with a gate-wise noise model of three or fewer generators per gate.
The engine also declines any work whose device call fails.

For `cost="gamma"` the engine returns summed fault rates and qiskit-paulice applies the
exponential function to them on the host, so the GPU's maths library never enters a score.
For `cost="LER"` it draws from the same random streams and Poisson tables as the built-in
scoring and counts shots as integers. qiskit-paulice's scoring engine guide describes what
is reproducible across platforms.

## Check the engine on a GPU

Conformance compares the engine with qiskit-paulice's built-in scoring, bit for bit, in 17
checks:

```sh
QISKIT_PAULICE_ENGINE=rocm python -c "
from qiskit_paulice import acceleration
for name, outcome, detail in acceleration.run_engine_conformance():
    print(outcome, name, detail)
"
```

Every check should report `passed`, and the gamma width sweep,
`device_matches_cpu_bit_for_bit`, should report that this engine accepted all seven
widths: 4, 16, 40, 64, 128, 192 and 256 qubits. Without a usable device qiskit-paulice
warns that the engine opened no device and every check reports `skipped`, which is also
what the CI workflow `engine_rocm.yml` checks. To run the full qiskit-paulice test suite
through the engine:

```sh
QISKIT_PAULICE_ENGINE=rocm pytest -W "error:The rocm scoring engine opened no device:RuntimeWarning" test
```

The warning filter matters: without it, the suite also passes when the engine opens no
device, since qiskit-paulice then only warns, scores everything itself, and skips the
conformance checks.
