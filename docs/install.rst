Installation instructions
=========================


Prerequisites
^^^^^^^^^^^^^

First, create a minimal environment with only Python installed in it. We recommend using `Python virtual environments <https://docs.python.org/3.10/tutorial/venv.html>`__.

.. code:: sh

    python3 -m venv /path/to/virtual/environment

Activate your new environment.

.. code:: sh

    source /path/to/virtual/environment/bin/activate

There are two primary ways to install this package: from PyPI or from source. The preferred method is to install from PyPI:

Install from PyPI
^^^^^^^^^^^^^^^^^

.. code:: sh

    pip install qiskit-paulice


Install from source
^^^^^^^^^^^^^^^^^^^

If you plan to develop in the repository or run the notebooks locally, you should install from source.

First, clone the ``qiskit-paulice`` repository.

.. code:: sh

    git clone git@github.com:Qiskit/qiskit-paulice.git

Next, install the Rust toolchain, upgrade pip, and enter the repository. Refer to the `Rust documentation <https://www.rust-lang.org/tools/install>`__
for instructions on installing the toolchain.

.. code:: sh
    
    ### <INSTALL RUST HERE> ###
    pip install --upgrade pip
    cd qiskit-paulice

The next step is to install ``qiskit-paulice`` to the virtual environment. If you plan to run the notebooks and their visualizations, install the notebook dependencies.
If you plan on developing in the repository, install the ``dev`` dependencies.

Adjust the options below to suit your needs.

.. code:: sh

    pip install tox notebook -e '.[notebook-dependencies,dev]'

If you installed the notebook dependencies, you can get started by running the notebooks in the docs.

.. code::

    cd docs/
    jupyter lab

Optional: score candidate checks with an acceleration engine
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

qiskit-paulice scores candidate checks itself. A separately installed engine can take over
some of that work, for example on a GPU. Coheriq, which discovers and enables engines, is
installed with qiskit-paulice, so only the engine package needs installing:

.. code:: sh

    pip install <engine-package>

The engine's own documentation covers its installation, supported hardware and limits. To
enable an engine and see what every engine guarantees, read
:doc:`the scoring engine guide <guides/hpc_acceleration>`.

The ROCm engine
"""""""""""""""

The ``engines/rocm`` directory of this repository holds ``qiskit-paulice-rocm``, an engine
named ``rocm`` that scores on an AMD GPU with 64-wide wavefronts; it has been validated
on an AMD Instinct MI355X. It is not published as a wheel: it builds from a checkout,
after qiskit-paulice itself, and needs CMake 3.26 or later and a ROCm install with the
HIP runtime and rocPRIM:

.. code:: sh

    pip install .
    pip install ./engines/rocm

``ROCM_PATH`` (default ``/opt/rocm``) locates the toolchain, and ``PAULICE_ROCM_ARCH``
(default ``gfx950``) takes a comma-separated list of GPU targets to compile for. Then
run with ``QISKIT_PAULICE_ENGINE=rocm``. On a GPU with 32-wide wavefronts, on a GPU whose
target was not among the ``PAULICE_ROCM_ARCH`` targets the engine was built for, or with no
GPU at all, the engine opens no device, and qiskit-paulice warns and scores everything
itself. Setting ``PAULICE_ROCM_PROFILE=1``
prints the time of each device stage to standard error. ``engines/rocm/README.md`` lists
the supported devices, the engine's limits, and how to run the conformance checks on a GPU.
