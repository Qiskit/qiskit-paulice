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

//! A broken engine must fail conformance, and one that only does what the
//! header allows must pass: the checks have to tell a wrong engine from a
//! right one. One registration serves every fault, since the fault is
//! switched at run time.

mod common;

use common::Fault;

/// The checks that failed with `fault` injected.
fn failures(fault: Fault) -> Vec<&'static str> {
    common::inject(fault);
    let results = common::run();
    assert!(
        results.iter().all(|(_, outcome, _)| *outcome != "skipped"),
        "{results:#?}"
    );
    results
        .into_iter()
        .filter(|(_, outcome, _)| *outcome == "failed")
        .map(|(name, _, _)| name)
        .collect()
}

#[test]
fn every_injected_fault_fails_conformance() {
    common::register();
    // The failing checks panic by design; keep their messages out of the log.
    std::panic::set_hook(Box::new(|_| {}));

    let gamma = failures(Fault::GammaCount);
    let logical = failures(Fault::LogicalCount);
    let draw = failures(Fault::DrawDuplicates);
    let by_kind = failures(Fault::GammaBlocksByKind);
    let overwrites = failures(Fault::OverwritesSample);
    let prefix = failures(Fault::RowPrefix);
    let clean = failures(Fault::None);
    let _ = std::panic::take_hook();

    assert!(
        gamma.contains(&"device_matches_cpu_bit_for_bit"),
        "{gamma:?}"
    );
    assert!(
        gamma.contains(&"device_hook_matches_evaluate_with_a_committed_check"),
        "{gamma:?}"
    );
    assert!(
        logical.contains(&"device_scores_a_host_sample_like_the_host"),
        "{logical:?}"
    );
    assert!(
        logical.contains(&"chunked_ler_matches_evaluate_with_a_committed_check"),
        "{logical:?}"
    );
    assert!(
        draw.contains(&"device_draw_matches_the_host_draw"),
        "{draw:?}"
    );
    assert!(
        draw.contains(&"device_leaves_the_stream_where_the_host_does"),
        "{draw:?}"
    );
    // Only the noise lists with readout ahead of depolarizing tell the two
    // orders apart, and the first gamma check has none.
    assert_eq!(
        by_kind,
        ["device_matches_cpu_across_noise_and_measurement_layouts"],
    );
    // Every other LER check packs rows narrower than 64 words.
    assert_eq!(prefix, ["device_scores_wide_rows_like_the_host"]);
    // The header lets every call but a draw discard the resident sample, so an
    // engine that overwrites it is still a conforming engine.
    assert!(overwrites.is_empty(), "{overwrites:?}");
    assert!(clean.is_empty(), "{clean:?}");
}
