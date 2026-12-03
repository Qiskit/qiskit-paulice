=====================================================
Accelerating candidate scoring with a scoring engine
=====================================================

qiskit-paulice scores candidate checks for ``cost="gamma"`` and ``cost="LER"`` with its own,
built-in scoring. A scoring engine is a separately installed package that can take over some
of that work, for example on a GPU. qiskit-paulice ships no engine, and each engine documents
its own installation, supported hardware and limits. This page covers what holds for every
engine: how one is enabled, which work it can take over, and what its results are guaranteed
to match.

Enabling an engine
==================

An engine is installed alongside qiskit-paulice. Engines are discovered and enabled through
`Coheriq <https://github.com/Qiskit/coheriq>`_, which qiskit-paulice installs as a dependency.
Select the engine by name before the first call to
:func:`~qiskit_paulice.checks.add_pauli_checks`, either by setting
``QISKIT_PAULICE_ENGINE=<name>`` before starting Python, or in code:

.. code:: python

    import coheriq
    import qiskit_paulice

    coheriq.enable_engine(qiskit_paulice, "<name>")

The choice is final for the rest of the process: a second registration is refused.

An engine that runs on a device, such as a GPU, opens the device whose index
``QISKIT_PAULICE_ENGINE_DEVICE`` gives. It defaults to ``0`` when unset or empty. A value that is
not an integer opens no device. If the engine opens no device, a ``RuntimeWarning`` says so and
qiskit-paulice scores every candidate itself.

:func:`qiskit_paulice.acceleration.scoring_engine_name` reports which engine is registered,
and :func:`qiskit_paulice.acceleration.run_engine_conformance` checks the registered engine
against the built-in scoring. Both install the enabled engine first, so the choice is final once
either is called.

What an engine scores
=====================

An engine returns the same costs as the built-in scoring. It declines any work it cannot score
that way, and qiskit-paulice scores that work itself, as it does without an engine. Each engine
also declines work past its own limits, such as a largest circuit width, and its documentation
lists them.

- **Gamma.** An engine is offered a batch only when the search has no stabilizers and its noise
  models are uniform depolarizing and readout only. Searches with other noise models, such as
  layered or gate-wise noise, or with stabilizers, always use the built-in scoring.
- **LER.** An engine draws the Monte Carlo sample as well as scoring it, from the same random
  streams as the built-in scoring. A seeded search therefore finds the same checks at the same
  costs with or without an engine.

What is reproducible
====================

Costs are held to two different bars.

- **With and without an engine, on the same machine: bit for bit.** An engine returns exactly
  the costs the built-in scoring computes on that machine, for both ``cost="gamma"`` and
  ``cost="LER"``. :func:`~qiskit_paulice.acceleration.run_engine_conformance` checks this.
- **Across platforms: close, but not always bit for bit.** A ``cost="gamma"`` score ends with the
  exponential function from the platform's maths library, whose last bit can differ between
  operating systems or library versions. The test suite pins these scores to a relative tolerance
  of ``1e-12``. ``cost="LER"`` counts are pinned exactly, on Linux, macOS and Windows. The tables
  the LER sample is drawn from also use the exponential function, so another maths library could
  in principle move a single draw, though a last-bit difference almost never does.

A change to how qiskit-paulice computes a cost shows up in those pinned values. If engines have
to follow it, the engine interface version is bumped, and an engine built for the old version is
refused.
