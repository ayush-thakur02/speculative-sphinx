// SPDX-License-Identifier: MIT
//! Prefix-tree structure and a documented approximate tree verifier.
//!
//! The linear `spec::verify_chain` is the exact reference. Tree verification in
//! this first release focuses on mask construction and a transparent structural
//! simulation; it is not a claim of exact tree-sampling equivalence.

use crate::distributions::normalize_in_place;
use crate::rng::Rng;
use crate::{Error, Result};

/// Builds an attention mask over candidate paths. `mask[j][i]` is true when
/// candidate `i` is a prefix of candidate `j`, so candidate `j` may attend to it.
pub fn build_tree_mask(candidates: &[Vec<usize>]) -> Result<Vec<Vec<bool>>> {
    if candidates.is_empty() {
        return Err(Error::input("tree must contain at least one candidate"));
    }
    for (index, candidate) in candidates.iter().enumerate() {
        if candidate.is_empty() {
            return Err(Error::input("candidates must not be empty"));
        }
        for other in (index + 1)..candidates.len() {
            if candidates[other] == *candidate {
                return Err(Error::input("duplicate tree candidate"));
            }
        }
    }
    let count = candidates.len();
    let mut mask = vec![vec![false; count]; count];
    for target in 0..count {
        for source in 0..count {
            let prefix = &candidates[source];
            mask[target][source] = prefix.len() <= candidates[target].len()
                && candidates[target][..prefix.len()] == *prefix;
        }
    }
    Ok(mask)
}

/// Generates all paths of `depth` tokens with `branching` choices per level.
pub fn full_tree(depth: usize, branching: usize) -> Result<Vec<Vec<usize>>> {
    if depth == 0 || branching == 0 {
        return Err(Error::input("depth and branching must be positive"));
    }
    let mut paths = vec![Vec::new()];
    for _ in 0..depth {
        let mut next = Vec::with_capacity(paths.len() * branching);
        for path in &paths {
            for token in 0..branching {
                let mut branch = path.clone();
                branch.push(token);
                next.push(branch);
            }
        }
        paths = next;
    }
    Ok(paths)
}

#[derive(Clone, Debug, PartialEq)]
pub struct TreeVerification {
    pub accepted_path: Vec<usize>,
    pub accepted: bool,
    pub sampled_fallback: usize,
}

/// Structural tree simulation. Each candidate's per-depth target/draft
/// probabilities are multiplied; the first candidate that passes a Bernoulli
/// acceptance test wins. If none pass, a fallback token is sampled from the
/// target at depth zero. This is intentionally approximate and is documented as
/// such.
pub fn verify_tree(
    candidates: &[Vec<usize>],
    target_probs: &[Vec<Vec<f64>>],
    draft_probs: &[Vec<Vec<f64>>],
    rng: &mut Rng,
) -> Result<TreeVerification> {
    let mask = build_tree_mask(candidates)?;
    let _ = mask;
    if target_probs.len() != draft_probs.len() {
        return Err(Error::shape("target/draft depth mismatch"));
    }
    for (candidate_index, candidate) in candidates.iter().enumerate() {
        if candidate.len() > target_probs.len() || candidate.len() > draft_probs.len() {
            return Err(Error::shape("candidate is deeper than the distributions"));
        }
        let mut target_product = 1.0f64;
        let mut draft_product = 1.0f64;
        for (depth, token) in candidate.iter().enumerate() {
            let target = &target_probs[depth];
            let draft = &draft_probs[depth];
            if target.len() != draft.len() || *token >= target.len() {
                return Err(Error::shape("invalid tree token or distribution"));
            }
            target_product *= target[*token];
            draft_product *= draft[*token];
        }
        let acceptance = if draft_product > 0.0 {
            (target_product / draft_product).min(1.0)
        } else {
            0.0
        };
        if rng.next_f64() < acceptance {
            let _ = candidate_index;
            return Ok(TreeVerification {
                accepted_path: candidate.clone(),
                accepted: true,
                sampled_fallback: candidate[0],
            });
        }
    }
    let fallback_distribution = &target_probs[0];
    let mut probabilities = fallback_distribution.clone();
    normalize_in_place(&mut probabilities)?;
    Ok(TreeVerification {
        accepted_path: Vec::new(),
        accepted: false,
        sampled_fallback: rng.sample(&probabilities),
    })
}
