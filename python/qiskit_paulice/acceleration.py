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

"""Optional scoring engines.

qiskit-paulice scores candidate checks itself unless a scoring engine is enabled.
An engine is a separately installed package, selected through `Coheriq
<https://github.com/Qiskit/coheriq>`_ before the first call to
:func:`~qiskit_paulice.checks.add_pauli_checks`, either with
``coheriq.enable_engine(qiskit_paulice, "<engine>")`` or by setting
``QISKIT_PAULICE_ENGINE=<engine>``.

The engine overrides one Coheriq candidate, :func:`scoring_engine`, to return
its native scoring table. qiskit-paulice calls that table from native code, so
there is no Python call per batch. An engine returns exactly the scores the
built-in scoring would, and declines any work it cannot score that way, which
qiskit-paulice then scores itself. :func:`run_engine_conformance` checks an
engine against the built-in scoring.
"""

from __future__ import annotations

import os
import threading
import warnings

from coheriq import AccelerationDomain

from ._internal._internal_r import register_scoring_engine as _register_scoring_engine
from ._internal._internal_r import run_engine_conformance as _run_engine_conformance
from ._internal._internal_r import scoring_engine_name as _scoring_engine_name
from ._internal._internal_r import (
    scoring_engine_session_available as _scoring_engine_session_available,
)


def _host_scoring_engine():
    """Return the native scoring table to install, or ``None`` for the built-in scoring.

    An engine overrides this to return a PyCapsule named
    ``qiskit_paulice.engine`` that carries a ``PauliceEngine`` table, as
    declared in ``include/paulice_engine.h``.
    """
    return None


_domain = AccelerationDomain("qiskit_paulice", env_prefix="QISKIT_PAULICE")
scoring_engine = _domain.acceleration_candidate(name="scoring_engine")(_host_scoring_engine)
_domain.materialize()

_install_lock = threading.Lock()
_installed = False


def install_scoring_engine() -> None:
    """Hand the enabled engine's table to the native layer, once per process.

    Called by :func:`~qiskit_paulice.checks.add_pauli_checks`. This is the first
    use of the Coheriq domain, so the engine choice is final afterwards.

    Warns with a :class:`RuntimeWarning` if the engine registers but opens no
    device, since qiskit-paulice then scores every candidate itself.
    """
    global _installed  # pylint: disable=global-statement
    with _install_lock:
        if _installed:
            return
        table = scoring_engine()
        no_device = False
        if table is not None:
            _register_scoring_engine(table)
            no_device = not _scoring_engine_session_available()
        _installed = True
    if no_device:
        device = os.environ.get("QISKIT_PAULICE_ENGINE_DEVICE")
        setting = "unset" if device is None else repr(device)
        warnings.warn(
            f"The {_scoring_engine_name()} scoring engine opened no device "
            f"(QISKIT_PAULICE_ENGINE_DEVICE is {setting}); qiskit-paulice will score every "
            "candidate itself.",
            RuntimeWarning,
            stacklevel=3,
        )


def scoring_engine_name() -> str | None:
    """Return the name of the installed scoring engine, or ``None``.

    Installs the enabled engine first, so calling this makes the engine choice
    final for the process.
    """
    install_scoring_engine()
    name: str | None = _scoring_engine_name()
    return name


def run_engine_conformance() -> list[tuple[str, str, str]]:
    """Check the installed engine against the built-in scoring, bit for bit.

    Installs the enabled engine first. Returns ``(check, outcome, detail)``
    for every check, where ``outcome`` is ``"passed"``, ``"failed"`` or
    ``"skipped"``. Every check is skipped when no engine is installed or it
    opens no device.
    """
    install_scoring_engine()
    results: list[tuple[str, str, str]] = _run_engine_conformance()
    return results
