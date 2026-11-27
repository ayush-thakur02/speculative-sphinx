// SPDX-License-Identifier: MIT
//! Exact speculative sampling for linear draft chains.

use crate::distributions::{residual, validate};
use crate::rng::Rng;
use crate::{Error, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct StepResult {
    pub token: usize,
    pub accepted: bool,
    pub resampled: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChainResult {
    pub tokens: Vec<usize>,
    pub accepted: usize,
    pub proposed: usize,
    pub rejected: bool,
}

/// One speculative step. The returned token is distributed exactly according
/// to `target` when `draft` is a valid proposal distribution.
pub fn step(target: &[f64], draft: &[f64], rng: &mut Rng) -> Result<StepResult> {
    if target.len() != draft.len() {
        return Err(Error::shape("target and draft lengths differ"));
    }
    validate(target)?;
    validate(draft)?;
    let token = rng.sample(draft);
    if draft[token] <= 0.0 {
        return Err(Error::input("draft sampled a zero-probability token"));
    }
    let acceptance = (target[token] / draft[token]).min(1.0);
    if rng.next_f64() < acceptance {
        return Ok(StepResult {
            token,
            accepted: true,
            resampled: false,
        });
    }
    let fallback = residual(target, draft)?;
    Ok(StepResult {
        token: rng.sample(&fallback),
        accepted: false,
        resampled: true,
    })
}

/// Verifies a chain of draft distributions. On full acceptance, a bonus token
/// is drawn from `bonus_target`; on rejection, the residual is sampled at the
/// rejected position and the chain stops.
pub fn verify_chain(
    targets: &[Vec<f64>],
    drafts: &[Vec<f64>],
    bonus_target: &[f64],
    rng: &mut Rng,
) -> Result<ChainResult> {
    if targets.len() != drafts.len() || targets.is_empty() {
        return Err(Error::shape("target and draft chains must have equal non-zero length"));
    }
    let vocab = targets[0].len();
    if bonus_target.len() != vocab {
        return Err(Error::shape("bonus target has the wrong vocabulary size"));
    }
    let mut tokens = Vec::new();
    let mut accepted = 0usize;
    for position in 0..targets.len() {
        if targets[position].len() != vocab || drafts[position].len() != vocab {
            return Err(Error::shape("chain distributions have inconsistent vocabularies"));
        }
        validate(&targets[position])?;
        validate(&drafts[position])?;
        let token = rng.sample(&drafts[position]);
        if drafts[position][token] <= 0.0 {
            return Err(Error::input("draft sampled a zero-probability token"));
        }
        let acceptance = (targets[position][token] / drafts[position][token]).min(1.0);
        if rng.next_f64() < acceptance {
            tokens.push(token);
            accepted += 1;
        } else {
            let fallback = residual(&targets[position], &drafts[position])?;
            tokens.push(rng.sample(&fallback));
            return Ok(ChainResult {
                tokens,
                accepted,
                proposed: position + 1,
                rejected: true,
            });
        }
    }
    validate(bonus_target)?;
    tokens.push(rng.sample(bonus_target));
    Ok(ChainResult {
        tokens,
        accepted,
        proposed: targets.len(),
        rejected: false,
    })
}
