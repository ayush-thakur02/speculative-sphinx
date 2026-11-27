// SPDX-License-Identifier: MIT
//! Exact single-step and chain speculative sampling tests.

use speculative_sphinx::distributions::residual;
use speculative_sphinx::rng::Rng;
use speculative_sphinx::spec::{step, verify_chain};

#[test]
fn single_step_matches_target_marginal() {
    let target = [0.7, 0.2, 0.1];
    let draft = [0.2, 0.5, 0.3];
    let mut rng = Rng::seeded(7);
    let mut counts = [0usize; 3];
    let samples = 50_000;
    for _ in 0..samples {
        counts[step(&target, &draft, &mut rng).unwrap().token] += 1;
    }
    for index in 0..3 {
        let empirical = counts[index] as f64 / samples as f64;
        assert!(
            (empirical - target[index]).abs() < 0.015,
            "token {index}: {empirical} vs {}",
            target[index]
        );
    }
}

#[test]
fn residual_is_zero_where_draft_dominates() {
    let target = [0.7, 0.2, 0.1];
    let draft = [0.2, 0.5, 0.3];
    let values = residual(&target, &draft).unwrap();
    assert_eq!(values[1], 0.0);
    assert!((values.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn identical_distributions_always_accept() {
    let target = [0.4, 0.3, 0.2, 0.1];
    let mut rng = Rng::seeded(3);
    for _ in 0..100 {
        let result = step(&target, &target, &mut rng).unwrap();
        assert!(result.accepted);
    }
}

#[test]
fn full_chain_adds_a_bonus_token() {
    let distribution = [0.25, 0.25, 0.25, 0.25];
    let targets = vec![distribution.to_vec(), distribution.to_vec()];
    let drafts = targets.clone();
    let mut rng = Rng::seeded(11);
    let result = verify_chain(&targets, &drafts, &distribution, &mut rng).unwrap();
    assert!(!result.rejected);
    assert_eq!(result.accepted, 2);
    assert_eq!(result.tokens.len(), 3);
}

#[test]
fn invalid_inputs_are_rejected() {
    let mut rng = Rng::seeded(1);
    assert!(step(&[0.5, 0.5], &[1.0], &mut rng).is_err());
    assert!(step(&[1.5, -0.5], &[0.5, 0.5], &mut rng).is_err());
    assert!(verify_chain(&[], &[], &[1.0], &mut rng).is_err());
}
