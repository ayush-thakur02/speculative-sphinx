// SPDX-License-Identifier: MIT
//! Tree mask and structural verification tests.

use speculative_sphinx::rng::Rng;
use speculative_sphinx::tree::{build_tree_mask, full_tree, verify_tree};

#[test]
fn prefix_mask_is_correct() {
    let candidates = vec![
        vec![0],
        vec![0, 0],
        vec![0, 1],
        vec![1],
    ];
    let mask = build_tree_mask(&candidates).unwrap();
    assert!(mask[0][0]);
    assert!(!mask[0][1]);
    assert!(mask[1][0]);
    assert!(mask[1][1]);
    assert!(!mask[1][2]);
    assert!(mask[2][0]);
    assert!(mask[2][2]);
    assert!(mask[3][3]);
    assert!(!mask[3][0]);
}

#[test]
fn full_tree_has_expected_size() {
    let paths = full_tree(3, 2).unwrap();
    assert_eq!(paths.len(), 8);
    assert!(paths.iter().all(|path| path.len() == 3));
}

#[test]
fn duplicate_and_empty_candidates_are_rejected() {
    assert!(build_tree_mask(&[]).is_err());
    assert!(build_tree_mask(&[vec![]]).is_err());
    assert!(build_tree_mask(&[vec![0], vec![0]]).is_err());
}

#[test]
fn structural_verification_returns_a_valid_result() {
    let candidates = vec![vec![0], vec![0, 1], vec![1]];
    let target = vec![vec![0.6, 0.4], vec![0.3, 0.7]];
    let draft = vec![vec![0.5, 0.5], vec![0.5, 0.5]];
    let mut rng = Rng::seeded(5);
    let result = verify_tree(&candidates, &target, &draft, &mut rng).unwrap();
    assert!(result.sampled_fallback < 2);
    if result.accepted {
        assert!(!result.accepted_path.is_empty());
    }
}
