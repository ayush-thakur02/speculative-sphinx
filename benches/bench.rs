// SPDX-License-Identifier: MIT
//! Draft-length and quality sweep benchmark.

use std::hint::black_box;
use std::time::Instant;

use speculative_sphinx::rng::Rng;
use speculative_sphinx::sim::{simulate, SimConfig};

fn main() {
    println!("quality,draft_length,steps,median_ms,tokens_per_step");
    for quality in [0.5f64, 0.7, 0.9] {
        for length in [1usize, 2, 4, 8] {
            let config = SimConfig {
                vocab: 64,
                draft_length: length,
                draft_quality: quality,
                temperature: 1.0,
                target_scale: 2.0,
                steps: 2_000,
            };
            let mut timings = Vec::new();
            let mut tokens = 0.0;
            for _ in 0..3 {
                let mut rng = Rng::seeded(42);
                let start = Instant::now();
                let stats = simulate(&config, &mut rng).unwrap();
                timings.push(start.elapsed().as_secs_f64() * 1000.0);
                tokens = stats.tokens_per_step();
                black_box(stats);
            }
            timings.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            println!(
                "{quality:.2},{length},{},{:.4},{tokens:.4}",
                config.steps,
                timings[1]
            );
        }
    }
}
