// SPDX-License-Identifier: MIT
//! Simulation behavior tests.

use speculative_sphinx::rng::Rng;
use speculative_sphinx::sim::{simulate, SimConfig};

#[test]
fn better_draft_quality_accepts_more() {
    let base = SimConfig {
        vocab: 32,
        draft_length: 4,
        draft_quality: 0.5,
        temperature: 1.0,
        target_scale: 2.0,
        steps: 2_000,
    };
    let mut low_rng = Rng::seeded(7);
    let low = simulate(&base, &mut low_rng).unwrap();
    let high_config = SimConfig {
        draft_quality: 0.95,
        ..base
    };
    let mut high_rng = Rng::seeded(7);
    let high = simulate(&high_config, &mut high_rng).unwrap();
    assert!(high.acceptance_rate() > low.acceptance_rate());
}

#[test]
fn simulation_is_deterministic() {
    let config = SimConfig {
        vocab: 16,
        draft_length: 3,
        draft_quality: 0.8,
        temperature: 1.0,
        target_scale: 1.5,
        steps: 200,
    };
    let mut first_rng = Rng::seeded(13);
    let mut second_rng = Rng::seeded(13);
    let first = simulate(&config, &mut first_rng).unwrap();
    let second = simulate(&config, &mut second_rng).unwrap();
    assert_eq!(first.accepted, second.accepted);
    assert_eq!(first.emitted, second.emitted);
    assert_eq!(first.tokens_per_step(), second.tokens_per_step());
}

#[test]
fn invalid_configuration_is_rejected() {
    let mut rng = Rng::seeded(1);
    let mut config = SimConfig::default();
    config.vocab = 1;
    assert!(simulate(&config, &mut rng).is_err());
    config.vocab = 16;
    config.draft_quality = 1.5;
    assert!(simulate(&config, &mut rng).is_err());
    config.draft_quality = 0.5;
    config.draft_length = 0;
    assert!(simulate(&config, &mut rng).is_err());
}
