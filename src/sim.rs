// SPDX-License-Identifier: MIT
//! Synthetic speculative-decoding throughput simulation.

use crate::distributions::softmax;
use crate::rng::Rng;
use crate::spec::verify_chain;
use crate::{Error, Result};

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub vocab: usize,
    pub draft_length: usize,
    pub draft_quality: f64,
    pub temperature: f64,
    pub target_scale: f64,
    pub steps: usize,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            vocab: 64,
            draft_length: 4,
            draft_quality: 0.7,
            temperature: 1.0,
            target_scale: 2.0,
            steps: 1_000,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SimStats {
    pub steps: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub resampled: usize,
    pub emitted: usize,
    pub rejected_steps: usize,
    pub target_forwards: usize,
    pub draft_forwards: usize,
}

impl SimStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    pub fn tokens_per_step(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.emitted as f64 / self.steps as f64
        }
    }

    pub fn estimated_speedup(&self) -> f64 {
        self.tokens_per_step()
    }
}

fn distribution(rng: &mut Rng, vocab: usize, scale: f64, temperature: f64) -> Result<Vec<f64>> {
    let logits: Vec<f64> = (0..vocab).map(|_| rng.normal() * scale).collect();
    let shifted: Vec<f64> = logits.iter().map(|value| value / temperature).collect();
    softmax(&shifted)
}

fn validate(config: &SimConfig) -> Result<()> {
    if config.vocab < 2 || config.draft_length == 0 || config.steps == 0 {
        return Err(Error::input(
            "vocab must be >=2 and draft_length/steps must be positive",
        ));
    }
    if !config.temperature.is_finite() || config.temperature <= 0.0 {
        return Err(Error::input("temperature must be positive and finite"));
    }
    if !config.target_scale.is_finite() || config.target_scale <= 0.0 {
        return Err(Error::input("target_scale must be positive and finite"));
    }
    if !(0.0..=1.0).contains(&config.draft_quality) {
        return Err(Error::input("draft_quality must be in [0, 1]"));
    }
    Ok(())
}

pub fn simulate(config: &SimConfig, rng: &mut Rng) -> Result<SimStats> {
    validate(config)?;
    let mut stats = SimStats::default();
    let noise = (1.0 - config.draft_quality) * 3.0;
    for _ in 0..config.steps {
        let mut targets = Vec::with_capacity(config.draft_length);
        let mut drafts = Vec::with_capacity(config.draft_length);
        for _ in 0..config.draft_length {
            let target = distribution(rng, config.vocab, config.target_scale, config.temperature)?;
            let draft_logits: Vec<f64> = (0..config.vocab)
                .map(|_| rng.normal() * noise)
                .collect();
            let mut draft = target.clone();
            for (value, noise_value) in draft.iter_mut().zip(draft_logits.iter()) {
                *value = (*value + noise_value / config.temperature).max(1e-18);
            }
            let sum: f64 = draft.iter().sum();
            for value in &mut draft {
                *value /= sum;
            }
            targets.push(target);
            drafts.push(draft);
        }
        let bonus = distribution(rng, config.vocab, config.target_scale, config.temperature)?;
        let result = verify_chain(&targets, &drafts, &bonus, rng)?;
        stats.steps += 1;
        stats.proposed += result.proposed;
        stats.accepted += result.accepted;
        stats.emitted += result.tokens.len();
        stats.target_forwards += 1;
        stats.draft_forwards += config.draft_length;
        if result.rejected {
            stats.rejected_steps += 1;
            stats.resampled += 1;
        }
    }
    Ok(stats)
}
