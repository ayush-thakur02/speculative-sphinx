// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]
//! Exact speculative sampling for linear draft chains, plus a documented
//! structural tree verifier and a synthetic throughput simulator.
//!
//! This project does not download or run a target or draft model. All
//! distributions are synthetic and all measurements are simulated.

pub mod distributions;
pub mod rng;
pub mod sim;
pub mod spec;
pub mod tree;

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Shape(String),
    InvalidInput(String),
    Io(String),
    Parse(String),
}

impl Error {
    pub fn shape(message: impl Into<String>) -> Self {
        Self::Shape(message.into())
    }

    pub fn input(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(message) => write!(f, "shape error: {message}"),
            Error::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Error::Io(message) => write!(f, "io error: {message}"),
            Error::Parse(message) => write!(f, "parse error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
