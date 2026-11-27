// SPDX-License-Identifier: MIT
//! Probability helpers for the speculative simulator.

use crate::{Error, Result};

pub fn softmax(logits: &[f64]) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(Error::input("logits must not be empty"));
    }
    if logits.iter().any(|value| !value.is_finite()) {
        return Err(Error::input("logits must be finite"));
    }
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probabilities: Vec<f64> = logits
        .iter()
        .map(|value| (value - maximum).exp())
        .collect();
    normalize_in_place(&mut probabilities)?;
    Ok(probabilities)
}

pub fn normalize_in_place(values: &mut [f64]) -> Result<()> {
    if values.is_empty() {
        return Err(Error::input("distribution must not be empty"));
    }
    let mut sum = 0.0;
    for value in values.iter() {
        if !value.is_finite() || *value < 0.0 {
            return Err(Error::input("probabilities must be finite and non-negative"));
        }
        sum += *value;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::input("distribution has zero mass"));
    }
    for value in values.iter_mut() {
        *value /= sum;
    }
    Ok(())
}

pub fn validate(probabilities: &[f64]) -> Result<()> {
    if probabilities.is_empty() {
        return Err(Error::input("distribution must not be empty"));
    }
    let mut sum = 0.0;
    for probability in probabilities {
        if !probability.is_finite() || *probability < 0.0 {
            return Err(Error::input("invalid probability"));
        }
        sum += *probability;
    }
    if (sum - 1.0).abs() > 1e-6 {
        return Err(Error::input("probabilities do not sum to one"));
    }
    Ok(())
}

/// Residual distribution `normalize(max(p - q, 0))`.
pub fn residual(target: &[f64], draft: &[f64]) -> Result<Vec<f64>> {
    if target.len() != draft.len() {
        return Err(Error::shape("target and draft lengths differ"));
    }
    validate(target)?;
    validate(draft)?;
    let mut values: Vec<f64> = target
        .iter()
        .zip(draft.iter())
        .map(|(p, q)| (p - q).max(0.0))
        .collect();
    normalize_in_place(&mut values)?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_has_expected_mass() {
        let target = [0.7, 0.2, 0.1];
        let draft = [0.2, 0.5, 0.3];
        let values = residual(&target, &draft).unwrap();
        assert!((values.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(values[1], 0.0);
    }

    #[test]
    fn softmax_normalizes() {
        let values = softmax(&[0.0, 1.0, 2.0]).unwrap();
        assert!((values.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
}
