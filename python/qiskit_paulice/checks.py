# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Functionality for finding effective spacetime Pauli checks."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import partial
from typing import Literal

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary as _SEL
from qiskit.quantum_info import Pauli
from qiskit.transpiler import PassManager
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import BasisTranslator, UnrollCustomDefinitions

from ._internal import Metric as _Metric
from ._internal import NoiseModel as _NoiseModel
from ._internal import pick_checks as _pick_checks
from ._internal.conversion import convert_noise_model as _convert_noise_model
from ._internal.conversion import convert_stabilizers as _convert_stabilizers
from ._internal.utils import validate_terminal_measurements as _validate_terminal_measurements
from .acceleration import install_scoring_engine as _install_scoring_engine
from .checked_circuit import CheckedCircuit
from .noise_models import NoiseModel


def add_pauli_checks(
    circuit: QuantumCircuit,
    target_qubits: Sequence[int],
    noise_model: NoiseModel,
    cost: Literal["gamma", "LER"] = "gamma",
    cost_nshots: int = 10_000,
    method: Literal["windowed", "genetic", "windowed_genetic"] = "windowed",
    ancilla_qubits: Sequence[int] | None = None,
    check_creg_name: str = "checks_c",
    check_qreg_name: str = "checks_q",
    seed: int | None = None,
    stabilizers: Sequence[Pauli | str] | Literal["all"] | None = None,
):
    r"""Add spacetime Pauli checks to a Clifford circuit.

    Checks are found for the circuit's terminal measurements or, when ``stabilizers`` is given,
    for stabilizers of the state the circuit prepares:

    - **Measurements** (``stabilizers=None``): ``circuit`` ends with Z-basis measurements. A
      check is valid if its forward-propagated image is diagonal on the measured qubits, so its
      syndrome bit is the parity of the check ancilla and the payload bits listed in
      :attr:`~qiskit_paulice.checked_circuit.CheckedCircuit.check_support`. The ``cost`` counts
      an error as logical if it flips a measured bit. The checks are only valid for this
      measurement basis.
    - **Stabilizers** (``stabilizers`` given): ``circuit`` contains no measurements. A check is
      valid if it back-propagates to a stabilizer of the input state
      :math:`|0\ldots0\rangle`, so its syndrome is the ancilla bit alone and it stays valid
      whatever is measured afterwards. The ``cost`` counts an error as logical if it flips one
      of the given stabilizers of the prepared state; with ``"all"`` that is any error that
      changes the state. The returned circuits measure only the check ancillas. Append your
      own basis rotations and payload measurements, then rebuild the
      :class:`~qiskit_paulice.checked_circuit.CheckedCircuit` with :func:`dataclasses.replace`
      so post-selection sees the final classical register layout.

    The check picking algorithm finds valid, low weight checks on each target qubit in the order
    they are specified in ``target_qubits`` and chooses the check which provides the most error
    detection coverage (i.e. minimizes the ``cost`` value). Once a check is committed on
    ``target_qubits[0]``, it will be set for the remainder of the algorithm and a search for a
    good check on ``target_qubits[1]`` will begin. For this reason, the ordering of
    ``target_qubits`` can have some impact on the set of checks produced by the function.

    This function produces :class:`~qiskit_paulice.checked_circuit.CheckedCircuit` instances containing numbers of
    checks ranging from ``0`` to one check per target qubit. It can be instructive to view the
    convergence of the cost function as more checks are added, as one may see convergence of the
    cost using fewer checks.

    .. note::
        The first call in a process installs the scoring engine enabled through Coheriq, if
        any, and that choice is final for the rest of the process. See
        :doc:`the scoring engine guide </guides/hpc_acceleration>`.

    Args:
        circuit: The Clifford circuit to dress with spacetime Pauli checks. Unless
            ``stabilizers`` is given, the circuit must be terminated with a measurement on at
            least one qubit, and a measured qubit may have nothing but barriers after its
            measurement (a ``ValueError`` is raised otherwise). With ``stabilizers`` it must
            contain no measurements.
            The circuit may be defined on virtual or physical qubits. If the circuit has a
            layout, the user must provide ``ancilla_qubits``.
        target_qubits: Qubit indices of ``circuit`` which will be used to entangle the check
            qubits to the payload. When ``circuit`` has a layout (ISA mode), these are physical
            qubit indices, in the same index space as ``ancilla_qubits``.
        noise_model: A noise model describing the effect of noise on the target device. This
            model will be used to estimate the effect of a given check during the check picking
            process. While one can generate a noise model from learned Pauli-Lindblad noise, a rougher
            approximation of the noise generated from backend benchmark data is often sufficient.
            Ancilla/target edges introduced by check insertion that aren't in the supplied
            ``GateWiseNoise`` or ``LayeredGateNoise`` are auto-inferred (median rate per Pauli pair
            across the supplied data); supply them explicitly to override. Idling noise is not
            supported and raises a ``ValueError``.
        cost: Metric to optimize. Can be ``"gamma"`` or ``"LER"`` (logical error rate).

            - ``"gamma"``: The gamma value associated with the inverse logical noise channel
              (i.e. the noise channel consisting of errors within the measurement lightcone that are
              undetectable by the checks).
            - ``"LER"``: The empirical logical error rate after postselection. Performs Monte Carlo
              simulations to calculate the fraction of postselected shots affected by uncovered logical noise.
        cost_nshots: Number of Monte Carlo shots used by Monte Carlo-based cost metrics (currently only ``"LER"``).
        method: Check picking method (``"windowed"``, ``"genetic"``, or ``"windowed_genetic"``). Each method
            will add checks to ``target_qubits`` sequentially. Once a check is committed to a given target
            qubit, it will not be undone as more checks are added. Each method picks checks which provide
            maximum error detection capability (i.e. lowest ``cost``).

            - ``"windowed"``: Sample small subsets of the wires on each target qubit to find good checks
            - ``"genetic"``: Evolve a set of candidate checks from the full wire-space of each target qubit
            - ``"windowed_genetic"``: Run a genetic search within random windows of wires on each target qubit
        ancilla_qubits: List of physical qubit indices (one per index in ``target_qubits``) specifying where to
            place the check ancillas in the output circuit. Required when ``circuit.layout`` is not ``None``.
            ``ancilla_qubits[i]`` will share entangling gates with ``target_qubits[i]`` when implementing the
            ``i``\\ th check.
        check_creg_name: Name of the classical register for check measurements (default: "checks_c")
        check_qreg_name: Name of the quantum register holding the check ancillas in the output circuits
            (default: "checks_q"). Ignored in ISA mode.
        seed: Random seed for controlling randomness during the search for good checks. While this seed controls
            some randomness in the algorithm, some non-determinism still exists when using either variety of
            genetic check picking method. With ``method="windowed"`` and a ``seed`` that is not ``None``, both
            ``cost="gamma"`` and ``cost="LER"`` are fully deterministic: the seed also fixes the Monte Carlo
            sample drawn by ``"LER"``, independently of the number of threads. Leaving ``seed`` as ``None``
            draws a fresh ``"LER"`` sample on every evaluation.
        stabilizers: Stabilizers of the state ``circuit`` prepares to find checks for, or ``None``
            to find checks for the circuit's terminal measurements. ``"all"`` protects the whole
            state. Otherwise a sequence of :class:`~qiskit.quantum_info.Pauli` or labels on the
            qubits of ``circuit`` in Qiskit convention, so the rightmost character of a label
            acts on qubit ``0``; a sign is permitted and ignored. In
            ISA mode they must act as the identity on every qubit outside the payload. Each must
            stabilize the prepared state, i.e. propagate back through the circuit to a product of
            ``Z``\ s (a ``ValueError`` is raised otherwise).

    Returns:
        A list of :class:`~qiskit_paulice.checked_circuit.CheckedCircuit` instances -- instances containing the bare circuit with
        no checks and one for each added check. The final element in the output contains the :class:`~qiskit_paulice.checked_circuit.CheckedCircuit`
        with checks on every target qubit, assuming a valid set of checks could be found.

        Each element's :attr:`~qiskit_paulice.checked_circuit.CheckedCircuit.circuit` is
        assembled the first time it is read, not before this function returns. Check
        metadata -- :attr:`~qiskit_paulice.checked_circuit.CheckedCircuit.cost` and the qubit
        tuples -- is always available, so reading only ``[c.cost for c in result]`` to watch
        the cost converge assembles nothing, and reading only ``result[-1].circuit``
        assembles one circuit instead of all of them. If the requested gate set cannot
        express the inserted checks, the resulting warning is raised on that first read
        rather than here.

    Raises:
        ValueError: ``circuit`` has no entangling gate, so there is nothing for a check to
            protect; a qubit has an instruction other than a barrier after its measurement; or
            a measurement targets a clbit outside every classical register.
        ValueError: ``circuit`` has neither terminal measurements nor ``stabilizers``, or has
            both. The checks are anchored at exactly one of the two.
        ValueError: An entry of ``stabilizers`` acts on a different number of qubits than
            ``circuit``, is not a stabilizer of the prepared state (it does not propagate back
            to a product of ``Z``\ s), or in ISA mode acts on a qubit outside the payload;
            ``stabilizers`` is an empty sequence or a string other than ``"all"``.
        ValueError: ``target_qubits`` are out of range, or in ISA mode are not payload qubits.
        ValueError: In ISA mode ``ancilla_qubits`` is missing, has a different length than
            ``target_qubits``, is out of range, repeats a qubit, or overlaps the payload.
        ValueError: ``check_creg_name`` or ``check_qreg_name`` equals the other or the name of
            a register ``circuit`` already has.
        ValueError: ``cost`` is not ``"gamma"`` or ``"LER"``; ``noise_model`` is empty, sets
            ``idling_noise``, or has a rate outside its allowed range (see
            :class:`~qiskit_paulice.noise_models.NoiseModel`).

    Example:
        Checks for a circuit's measurements post-select its results directly:

        .. code-block:: python

            from qiskit import QuantumCircuit
            from qiskit_paulice import NoiseModel, add_pauli_checks

            circuit = QuantumCircuit(3)
            circuit.h(0)
            circuit.cx(0, 1)
            circuit.s(1)
            circuit.cx(1, 2)
            circuit.measure_all()

            checked = add_pauli_checks(circuit, [1], NoiseModel(gate_noise=1e-3))[-1]
            accept = checked.get_postselection_method()  # takes a bitstring of ``checked.circuit``

        Checks for stabilizers leave the payload unmeasured. Measure it however you like, then
        rebind the checked circuit so post-selection reads the final registers:

        .. code-block:: python

            from dataclasses import replace
            from qiskit import ClassicalRegister

            payload = circuit.remove_final_measurements(inplace=False)
            noise = NoiseModel(gate_noise=1e-3)
            checked = add_pauli_checks(payload, [1], noise, stabilizers="all")[-1]

            measured = checked.circuit.copy()
            measured.h(range(3))  # any basis rotation of the payload
            meas = ClassicalRegister(3, "meas")
            measured.add_register(meas)
            measured.measure(range(3), meas)
            checked = replace(checked, circuit=measured)
            accept = checked.get_postselection_method()  # takes a bitstring of ``measured``

    References:
        S. Martiel and A. Javadi-Abhari, *Low-overhead error detection with spacetime codes*,
        `arXiv:2504.15725 <https://arxiv.org/abs/2504.15725>`_. Supplementary Sections II to VI
        describe how effective checks are found.
    """
    # Set global random seed if provided for full reproducibility
    if seed is not None:
        np.random.seed(seed)

    if cost.lower() == "gamma":
        metric = _Metric.gamma()
    elif cost.lower() == "ler":
        metric = _Metric.logical_error_rate(cost_nshots, seed)
    else:
        raise ValueError(f"Invalid cost value: {cost}")

    _install_scoring_engine()
    _validate_terminal_measurements(circuit)
    has_measurements = any(inst.operation.name == "measure" for inst in circuit.data)
    if stabilizers is None and not has_measurements:
        raise ValueError(
            "Input circuit has no measurements. Terminate it with measurements to find checks "
            "for them, or pass `stabilizers` to find checks for stabilizers of the state it "
            "prepares."
        )
    if stabilizers is not None and has_measurements:
        raise ValueError(
            "`stabilizers` was given but the input circuit contains measurements; the two are "
            "mutually exclusive. Remove the measurements (e.g. "
            "`circuit.remove_final_measurements()`) to find checks for stabilizers, or drop "
            "`stabilizers` to find checks for the measurements."
        )
    if isinstance(stabilizers, Pauli) or (isinstance(stabilizers, str) and stabilizers != "all"):
        raise ValueError(
            f"Invalid stabilizers value: {stabilizers!r}; expected 'all' or a sequence of Paulis."
        )
    if stabilizers is not None and not isinstance(stabilizers, str) and len(stabilizers) == 0:
        raise ValueError("`stabilizers` is empty; pass at least one stabilizer or 'all'.")
    circuit = circuit.copy()

    # Capture the input circuit's gate set (basis) up front. The picker
    # resynthesizes circuits into its own internal Clifford basis, so the
    # outputs are translated back into this basis before returning -- otherwise
    # an ISA circuit comes back on the right qubits but in the wrong gate set.
    output_basis = _input_basis_gates(circuit)

    virtual_circuit, measurement_info, cregs, qregs = _strip_measurements_cregs_barriers(circuit)

    # ISA mode: input has been transpiled with an `initial_layout`, so qubit
    # indices in `circuit` are physical and `circuit.layout` records the
    # original-virtual -> physical mapping. We run the picker on a small
    # virtual payload and lift the result back onto the input's full physical
    # qreg layout, routing each new ancilla to `ancilla_qubits[i]`.
    is_isa = circuit.layout is not None
    payload_phys: list[int] = []

    if is_isa:
        if ancilla_qubits is None:
            raise ValueError(
                "Input circuit was transpiled onto a layout (has a `circuit.layout`); "
                "`add_pauli_checks` cannot infer where to place the check ancillas. "
                "Pass `ancilla_qubits` (one physical qubit index per target, in the "
                "same order as `target_qubits`)."
            )
        ancilla_qubits = list(ancilla_qubits)
        if len(ancilla_qubits) != len(target_qubits):
            raise ValueError(
                f"`ancilla_qubits` must have one entry per target "
                f"(got {len(ancilla_qubits)} for {len(target_qubits)} targets)."
            )
        if any(not 0 <= a < circuit.num_qubits for a in ancilla_qubits):
            raise ValueError(
                f"`ancilla_qubits` must be physical qubit indices in "
                f"[0, {circuit.num_qubits}); got {ancilla_qubits}."
            )
        if len(set(ancilla_qubits)) != len(ancilla_qubits):
            raise ValueError(f"`ancilla_qubits` contains duplicates: {ancilla_qubits}")

        payload_phys = list(circuit.layout.initial_index_layout(filter_ancillas=True))
        overlap = sorted(set(ancilla_qubits) & set(payload_phys))
        if overlap:
            raise ValueError(
                f"`ancilla_qubits` overlap with payload qubits {overlap}; pick "
                f"physical qubits not used by the payload."
            )

        # Rebuild the virtual circuit on the smaller `len(payload_phys)` width
        # by remapping physical qubit indices back to original virtual ones.
        phys_to_virt = {p: v for v, p in enumerate(payload_phys)}
        virtual_circuit = QuantumCircuit(len(payload_phys))
        for inst in circuit.data:
            if inst.operation.name in ("measure", "barrier"):
                continue
            old = [circuit.find_bit(q).index for q in inst.qubits]
            if all(q in phys_to_virt for q in old):
                virtual_circuit.append(inst.operation, [phys_to_virt[q] for q in old])

        measured_qubits = list(
            {phys_to_virt[m[0]] for m in measurement_info if m[0] in phys_to_virt}
        )

        # target_qubits are physical indices the payload occupies (same index
        # space as ancilla_qubits); map them to payload-virtual for the picker.
        target_phys = [int(q) for q in target_qubits]
        not_payload = sorted(set(target_phys) - set(payload_phys))
        if not_payload:
            raise ValueError(
                f"target_qubits {not_payload} are not payload qubits of the "
                f"transpiled circuit. In ISA mode (the circuit has a layout), "
                f"`target_qubits` must be physical qubit indices the payload "
                f"occupies -- the same index space as `ancilla_qubits`."
            )
        picker_targets = [phys_to_virt[q] for q in target_phys]

        # In ISA mode no new qreg is added (we reuse existing physical qubits);
        # only the check_creg_name needs to be collision-free.
        if any(cr.name == check_creg_name for cr in cregs):
            raise ValueError(
                f"Input circuit already has a classical register named "
                f"{check_creg_name!r}; pass a different `check_creg_name`."
            )
    else:
        # `ancilla_qubits` has no effect for non-ISA circuits; silently ignore
        # so callers can pass the same args dict in both modes.
        ancilla_qubits = None

        # Reject register-name collisions up front so the output circuits are well-formed.
        if check_qreg_name == check_creg_name:
            raise ValueError(
                f"check_qreg_name and check_creg_name must differ ({check_qreg_name!r} given for both); "
                f"Qiskit forbids two registers in the same circuit sharing a name."
            )
        if any(qr.name == check_qreg_name for qr in qregs):
            raise ValueError(
                f"Input circuit already has a quantum register named {check_qreg_name!r}; "
                f"pass a different `check_qreg_name`."
            )
        if any(cr.name == check_creg_name for cr in cregs):
            raise ValueError(
                f"Input circuit already has a classical register named {check_creg_name!r}; "
                f"pass a different `check_creg_name`."
            )

        measured_qubits = list(set(m[0] for m in measurement_info))

        # Non-ISA: target_qubits index the circuit you passed.
        n = virtual_circuit.num_qubits
        out_of_range = sorted({int(q) for q in target_qubits if not 0 <= int(q) < n})
        if out_of_range:
            raise ValueError(
                f"target_qubits {out_of_range} are out of range for a {n}-qubit "
                f"circuit. If these are physical qubit indices, transpile/lay out "
                f"the circuit onto hardware first (then pass physical targets in "
                f"ISA mode) before calling add_pauli_checks."
            )
        picker_targets = [int(q) for q in target_qubits]

    # Stabilizer mode: every check may back-propagate to any stabilizer of the |0...0> input
    # ("all"), while the cost only protects the stabilizers the caller named, mapped to the
    # input side of the payload circuit.
    picker_stabilizers = None if stabilizers is None else "all"
    logical_stabilizers = (
        _convert_stabilizers(
            stabilizers, virtual_circuit, payload_phys if is_isa else None, circuit.num_qubits
        )
        if stabilizers is not None and not isinstance(stabilizers, str)
        else None
    )

    _gate_noise = _convert_noise_model(noise_model, circuit)
    _noise_model = [_gate_noise] if _gate_noise is not None else []
    if noise_model.readout_noise is not None:
        _noise_model.append(_NoiseModel.readout(noise_model.readout_noise))
    result = _pick_checks(
        virtual_circuit,
        picker_targets,
        _noise_model,
        measured_qubits=measured_qubits,
        stabilizers=picker_stabilizers,
        logical_stabilizers=logical_stabilizers,
        metric=metric,
        method=method,
        seed=seed,
        verbose=False,
    )

    # The picker may not place a check on every requested target (e.g. a wire
    # too shallow to support one); `committed_targets` lists the targets that
    # actually got a check, in commit order. Checks occupy ancilla slots in that
    # same order, so the committed ancillas are the first `m` slots after the
    # payload -- recompute `check_qubits` from that rather than trusting the
    # station's formula, which assumes every target committed.
    committed = result.committed_targets
    n_payload_v = virtual_circuit.num_qubits
    m = len(committed)
    result.check_qubits = list(range(n_payload_v, n_payload_v + m))
    if stabilizers is not None:
        # A check found for stabilizers is read from its ancilla alone; the picker reports no
        # payload bits to XOR in.
        result.virtual_zs = [[q] for q in result.check_qubits]

    # The picker's raw variants, in the package's internal Clifford basis and on
    # the picker's own qubit layout. Reassembling a variant is expensive, so
    # `_assemble` runs per variant, on demand.
    variants = result.circuits

    if is_isa:
        # Lift each picker variant onto the input ISA's physical-qubit layout.
        # Each committed check keeps the ancilla the caller paired with its
        # target, reordered into commit order.
        anc_list = list(ancilla_qubits)  # type: ignore[arg-type]
        committed_anc = [anc_list[picker_targets.index(t)] for t in committed]

        def _rebuild(k: int) -> QuantumCircuit:
            return _lift_to_isa_circuit(
                variant=variants[k],
                qregs=qregs,
                cregs=cregs,
                measurement_info=measurement_info,
                num_payload_virtual=n_payload_v,
                num_active_checks=k,
                payload_phys=payload_phys,
                ancilla_qubits=committed_anc,
                check_creg_name=check_creg_name,
            )

        # `virtual_zs` and `check_qubits` reference virtual indices into the
        # small payload-only circuit. Remap them to the physical indices used by
        # the lifted output so post-selection reads the right measurement bits.
        result.virtual_zs = [
            [payload_phys[q] if q < n_payload_v else committed_anc[q - n_payload_v] for q in vzs]
            for vzs in result.virtual_zs
        ]
        result.check_qubits = list(committed_anc)
        target_qubits_out = [payload_phys[t] for t in committed]
    else:
        all_check_qubits = list(result.check_qubits)

        def _rebuild(k: int) -> QuantumCircuit:
            # Restore original measurements and add check measurements (non-ISA path).
            return _restore_variant(
                variants[k],
                num_active_checks=k,
                measurement_info=measurement_info,
                cregs=cregs,
                num_original_qubits=n_payload_v,
                qregs=qregs,
                check_qubits=all_check_qubits,
                check_creg_name=check_creg_name,
                check_qreg_name=check_qreg_name,
            )

        target_qubits_out = list(committed)

    def _assemble(k: int) -> QuantumCircuit:
        # Re-express the output in the input circuit's basis. The picker emits
        # its internal Clifford basis ({h, cx, cz, s, sx, sdg, sxdg}); translate
        # back so the returned circuit matches the gate set the caller
        # transpiled to.
        return _translate_to_basis(_rebuild(k), output_basis)

    # Build the public per-variant list. `result.costs[k]` is the picker metric
    # after committing the first `k` checks.
    costs = result.costs
    target_qubits_tuple = tuple(target_qubits_out)
    check_qubits_tuple = tuple(result.check_qubits)
    check_support_tuple = tuple(tuple(s) for s in result.virtual_zs)
    return [
        CheckedCircuit._deferred(
            partial(_assemble, k),
            target_qubits=target_qubits_tuple[:k],
            check_qubits=check_qubits_tuple[:k],
            check_support=check_support_tuple[:k],
            cost=costs[k],
            cost_metric=cost,
        )
        for k in range(len(variants))
    ]


def _input_basis_gates(circuit: QuantumCircuit) -> list[str]:
    """Return the gate set (basis) used by ``circuit``, excluding directives.

    Measurements and barriers are ignored. The returned names are used to
    translate the picker's output back into the caller's basis.

    Raises:
        ValueError: if ``circuit`` contains no entangling (multi-qubit) gate.
            Spacetime Pauli checks detect errors propagating through entangling
            gates, so a circuit without any is unsupported -- and a
            single-qubit-only basis could not even express the entangling gates
            the checks introduce.
    """
    basis: set[str] = set()
    has_entangling = False
    for inst in circuit.data:
        name = inst.operation.name
        if name in ("measure", "barrier"):
            continue
        basis.add(name)
        if inst.operation.num_qubits >= 2:
            has_entangling = True
    if not has_entangling:
        raise ValueError(
            "Input circuit has no entangling (multi-qubit) gates. "
            "add_pauli_checks finds checks that detect errors on entangling "
            "gates, so a circuit without any is unsupported."
        )
    return sorted(basis)


def _translate_to_basis(circuit: QuantumCircuit, basis_gates: list[str]) -> QuantumCircuit:
    """Re-express ``circuit`` in ``basis_gates`` via basis translation only.

    No coupling map or target is supplied, so this performs a local gate-set
    translation without any routing or relayout -- qubit placement (and any ISA
    layout) is preserved. Registers and measurements pass through unchanged.
    """
    pm = PassManager(
        [
            UnrollCustomDefinitions(_SEL, basis_gates),
            BasisTranslator(_SEL, basis_gates),
        ]
    )
    try:
        return pm.run(circuit)
    except TranspilerError:
        # The input basis can't express the checks the picker inserted -- it is
        # not universal (e.g. {h, cx}, with no phase gate, as for a virtual GHZ).
        # Leave the circuit in the package's internal Clifford basis.
        warnings.warn(
            f"Could not re-express the output in the input gate set {sorted(basis_gates)}; "
            "it is not universal for the inserted checks. Returning the circuit in the "
            "internal Clifford basis instead.",
            stacklevel=2,
        )
        return circuit


def _strip_measurements_cregs_barriers(circuit: QuantumCircuit):
    """Strip measurements, classical registers, and barriers from a circuit.

    Returns:
        tuple: (virtual_circuit, measurement_info, cregs, qregs) where:
            - virtual_circuit: Circuit without measurements, barriers, or cregs
            - measurement_info: List of (qubit_idx, clbit_idx, creg_name) tuples
            - cregs: List of ClassicalRegister objects from the input
            - qregs: List of QuantumRegister objects from the input (preserved so
              the output circuit can be rebuilt with the same payload-register
              layout, with any check ancillas appended in their own register).
    """
    measurement_info = []
    for inst in circuit.data:
        if inst.operation.name == "measure":
            qubit_idx = circuit.find_bit(inst.qubits[0]).index
            clbit = inst.clbits[0]
            for creg in circuit.cregs:
                if clbit in creg:
                    measurement_info.append((qubit_idx, creg.index(clbit), creg.name))
                    break
            else:
                raise ValueError(
                    "add_pauli_checks does not support measurements into loose Clbits "
                    "(Clbits not in any ClassicalRegister). Add the clbit to a "
                    "ClassicalRegister before calling."
                )

    cregs = list(circuit.cregs)
    qregs = list(circuit.qregs)

    # Create virtual circuit without measurements, barriers, or classical bits
    virtual_circuit = QuantumCircuit(circuit.num_qubits)
    for inst in circuit.data:
        if inst.operation.name not in ("measure", "barrier"):
            qubit_indices = [circuit.find_bit(q).index for q in inst.qubits]
            virtual_circuit.append(inst.operation, qubit_indices)

    return virtual_circuit, measurement_info, cregs, qregs


def _remove_inactive_qubits(
    circuit,
    num_original_qubits,
    num_active_checks,
    qregs=None,
    check_qreg_name="checks_q",
):
    """Drop inactive ancillas and rebuild with a payload + dedicated check register.

    The output circuit's quantum-register layout is ``[*qregs, pchecks_qreg]``
    when ``num_active_checks > 0``, or just ``[*qregs]`` for the bare circuit
    (``circ_idx == 0``). Old qubit indices ``[0, num_original_qubits)`` map onto
    the payload qregs (in the order given), and ``[num_original_qubits,
    num_original_qubits + num_active_checks)`` map onto the new check qreg.
    Gates touching inactive ancillas (indices beyond that range) are dropped.

    Args:
        circuit: Circuit with all ancilla qubits allocated by the picker.
        num_original_qubits: Number of qubits in the input payload.
        num_active_checks: Number of check ancillas to keep for this variant.
        qregs: Quantum registers from the original input circuit. If None or the
            sizes don't sum to ``num_original_qubits``, falls back to a single
            anonymous payload register.
        check_qreg_name: Name for the new register holding active check ancillas.

    Returns:
        New circuit with the chosen qreg layout.
    """
    if qregs is None or sum(qr.size for qr in qregs) != num_original_qubits:
        qregs = [QuantumRegister(num_original_qubits, "q")]

    payload_qubits = [q for qr in qregs for q in qr]
    if num_active_checks > 0:
        check_qreg = QuantumRegister(num_active_checks, check_qreg_name)
        new_circuit = QuantumCircuit(*qregs, check_qreg)
        qubit_objects = payload_qubits + list(check_qreg)
    else:
        new_circuit = QuantumCircuit(*qregs)
        qubit_objects = payload_qubits

    n_keep = len(qubit_objects)
    for inst in circuit.data:
        if inst.operation.name in ("measure", "barrier"):
            continue
        old_qubits = [circuit.find_bit(q).index for q in inst.qubits]
        if all(q < n_keep for q in old_qubits):
            new_circuit.append(inst.operation, [qubit_objects[q] for q in old_qubits])

    return new_circuit


def _lift_to_isa_circuit(
    variant,
    qregs,
    cregs,
    measurement_info,
    num_payload_virtual,
    num_active_checks,
    payload_phys,
    ancilla_qubits,
    check_creg_name="checks_c",
):
    """Lift a picker-output variant onto an ISA circuit's qreg layout.

    The picker runs on a small virtual payload (``num_payload_virtual`` qubits)
    plus appended ancillas at virtual indices ``[num_payload_virtual, ...)``.
    This helper rebuilds the variant on the *input* ISA circuit's full-width
    quantum registers, mapping virtual qubit indices to physical ones:

    * virtual ``v < num_payload_virtual`` -> physical ``payload_phys[v]``
    * virtual ``num_payload_virtual + j`` (``j < num_active_checks``) ->
      physical ``ancilla_qubits[j]``
    * gates touching higher (inactive) ancilla indices are dropped

    Original measurements are restored at their physical qubit positions, and
    a fresh ``check_creg_name`` ClassicalRegister of width
    ``num_active_checks`` records the active check ancillas' Z outcomes.
    """
    new_circuit = QuantumCircuit(*qregs)
    for cr in cregs:
        new_circuit.add_register(cr)

    def _remap(q):
        if q < num_payload_virtual:
            return payload_phys[q]
        if q < num_payload_virtual + num_active_checks:
            return ancilla_qubits[q - num_payload_virtual]
        return None

    for inst in variant.data:
        if inst.operation.name in ("measure", "barrier"):
            continue
        old = [variant.find_bit(q).index for q in inst.qubits]
        new = [_remap(q) for q in old]
        if any(nq is None for nq in new):
            continue
        new_circuit.append(inst.operation, new)

    for qubit_idx, clbit_idx, creg_name in measurement_info:
        creg = next(reg for reg in new_circuit.cregs if reg.name == creg_name)
        new_circuit.measure(qubit_idx, creg[clbit_idx])

    if num_active_checks > 0:
        check_creg = ClassicalRegister(num_active_checks, name=check_creg_name)
        new_circuit.add_register(check_creg)
        for j in range(num_active_checks):
            new_circuit.measure(ancilla_qubits[j], check_creg[j])

    return new_circuit


def _restore_variant(
    variant,
    num_active_checks,
    measurement_info,
    cregs,
    num_original_qubits,
    qregs=None,
    check_qubits=None,
    check_creg_name="checks_c",
    check_qreg_name="checks_q",
):
    """Rebuild one picker variant with its measurements and classical registers.

    Args:
        variant: Picker output circuit with all ancillas allocated.
        num_active_checks: Number of check ancillas this variant keeps.
        measurement_info: List of (qubit_idx, clbit_idx, creg_name) tuples
        cregs: List of ClassicalRegister objects to restore
        num_original_qubits: Number of qubits in the original circuit (before adding checks)
        qregs: List of QuantumRegister objects from the input circuit (preserved
            in the output's payload-qreg layout). Defaults to a single anonymous
            register sized ``num_original_qubits`` if not provided.
        check_qubits: List of all ancilla qubit indices for Pauli checks (optional)
        check_creg_name: Name of the classical register for check measurements
        check_qreg_name: Name of the quantum register holding active check ancillas

    Returns:
        The rebuilt circuit, in the picker's internal basis.
    """
    circ = _remove_inactive_qubits(
        variant,
        num_original_qubits,
        num_active_checks,
        qregs=qregs,
        check_qreg_name=check_qreg_name,
    )

    for creg in cregs:
        circ.add_register(creg)

    for qubit_idx, clbit_idx, creg_name in measurement_info:
        creg = next(reg for reg in circ.cregs if reg.name == creg_name)
        circ.measure(qubit_idx, creg[clbit_idx])

    # Active check ancillas occupy the dedicated `check_qreg`, which lives
    # at the tail of the qubit list (indices [num_original_qubits, ...)).
    if check_qubits and num_active_checks > 0:
        check_creg = ClassicalRegister(num_active_checks, name=check_creg_name)
        circ.add_register(check_creg)
        for idx in range(num_active_checks):
            qubit_idx = num_original_qubits + idx
            circ.measure(qubit_idx, check_creg[idx])

    return circ
