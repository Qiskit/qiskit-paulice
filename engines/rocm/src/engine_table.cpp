// This code is part of Qiskit.
//
// (C) Copyright IBM 2026
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

#include "paulice_rocm.h"

// The kernels implement version 1 of the interface. A version bump fails this
// build until they are updated for it, rather than rebuilding them unchanged
// under the new version.
static_assert(PAULICE_ENGINE_ABI_VERSION == 1,
              "paulice_engine.h has a new ABI version; update the ROCm engine for it");

namespace {

const PauliceEngine kEngine = {
    PAULICE_ENGINE_ABI_VERSION,
    sizeof(PauliceEngine),
    "rocm",
    paulice_rocm_device_count,
    paulice_rocm_create,
    paulice_rocm_destroy,
    paulice_rocm_gamma_batch,
    paulice_rocm_ler_sample_score,
    paulice_rocm_ler_score,
    paulice_rocm_ler_draw_parity,
    paulice_rocm_ler_transpose,
};

} // namespace

const PauliceEngine *paulice_rocm_engine(void) { return &kEngine; }
