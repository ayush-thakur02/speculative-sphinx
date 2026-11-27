// SPDX-License-Identifier: MIT
//! Command-line speculative-decoding experiments.

use std::collections::HashMap;

use speculative_sphinx::rng::Rng;
use speculative_sphinx::sim::{simulate, SimConfig};
use speculative_sphinx::tree::{build_tree_mask, full_tree};
use speculative_sphinx::Result;

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }
    let options = parse_options(&args[2..]);
    match args[1].as_str() {
        "simulate" => command_simulate(&options),
        "grid" => command_grid(&options),
        "tree" => command_tree(&options),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(speculative_sphinx::Error::input(format!(
            "unknown command {other:?}; run with --help"
        ))),
    }
}

fn command_simulate(options: &HashMap<String, String>) -> Result<()> {
    let mut rng = Rng::seeded(u64_option(options, "--seed", 42)?);
    let config = config_from_options(options)?;
    let stats = simulate(&config, &mut rng)?;
    println!(
        "steps={} draft_length={} quality={:.3} vocab={}",
        stats.steps, config.draft_length, config.draft_quality, config.vocab
    );
    println!(
        "accepted={} proposed={} acceptance_rate={:.4} resampled={} rejected_steps={}",
        stats.accepted,
        stats.proposed,
        stats.acceptance_rate(),
        stats.resampled,
        stats.rejected_steps
    );
    println!(
        "emitted={} tokens_per_step={:.4} target_forwards={} draft_forwards={}",
        stats.emitted,
        stats.tokens_per_step(),
        stats.target_forwards,
        stats.draft_forwards
    );
    Ok(())
}

fn command_grid(options: &HashMap<String, String>) -> Result<()> {
    let qualities = list_f64(options, "--qualities", &[0.5, 0.7, 0.9])?;
    let lengths = list_usize(options, "--lengths", &[1, 2, 4, 8])?;
    let base = config_from_options(options)?;
    let seed = u64_option(options, "--seed", 42)?;
    println!("quality,draft_length,acceptance_rate,tokens_per_step,resampled_rate");
    for quality in qualities {
        for length in &lengths {
            let config = SimConfig {
                draft_length: *length,
                draft_quality: quality,
                ..base.clone()
            };
            let mut rng = Rng::seeded(seed);
            let stats = simulate(&config, &mut rng)?;
            let resampled_rate = if stats.steps == 0 {
                0.0
            } else {
                stats.resampled as f64 / stats.steps as f64
            };
            println!(
                "{quality:.3},{length},{:.4},{:.4},{:.4}",
                stats.acceptance_rate(),
                stats.tokens_per_step(),
                resampled_rate
            );
        }
    }
    Ok(())
}

fn command_tree(options: &HashMap<String, String>) -> Result<()> {
    let depth = usize_option(options, "--depth", 3)?;
    let branching = usize_option(options, "--branching", 2)?;
    let candidates = full_tree(depth, branching)?;
    let mask = build_tree_mask(&candidates)?;
    let visible: usize = mask.iter().flatten().filter(|value| **value).count();
    println!(
        "depth={depth} branching={branching} candidates={} mask_entries={} visible={visible}",
        candidates.len(),
        mask.len() * mask.len()
    );
    for (index, candidate) in candidates.iter().take(8).enumerate() {
        println!(
            "candidate[{index}]={candidate:?} visible_to={}",
            mask[index].iter().filter(|value| **value).count()
        );
    }
    Ok(())
}

fn config_from_options(options: &HashMap<String, String>) -> Result<SimConfig> {
    let config = SimConfig {
        vocab: usize_option(options, "--vocab", 64)?,
        draft_length: usize_option(options, "--draft-length", 4)?,
        draft_quality: f64_option(options, "--quality", 0.7)?,
        temperature: f64_option(options, "--temperature", 1.0)?,
        target_scale: f64_option(options, "--target-scale", 2.0)?,
        steps: usize_option(options, "--steps", 1_000)?,
    };
    if config.vocab < 2 || config.draft_length == 0 || config.steps == 0 {
        return Err(speculative_sphinx::Error::input("invalid simulation dimensions"));
    }
    Ok(config)
}

fn parse_options(args: &[String]) -> HashMap<String, String> {
    let mut options = HashMap::new();
    let mut index = 0;
    while index < args.len() {
        if args[index].starts_with("--") && index + 1 < args.len() {
            options.insert(args[index].clone(), args[index + 1].clone());
            index += 2;
        } else {
            index += 1;
        }
    }
    options
}

fn usize_option(options: &HashMap<String, String>, name: &str, default: usize) -> Result<usize> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| speculative_sphinx::Error::input(format!("{name} must be an integer"))),
        None => Ok(default),
    }
}

fn u64_option(options: &HashMap<String, String>, name: &str, default: u64) -> Result<u64> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| speculative_sphinx::Error::input(format!("{name} must be an integer"))),
        None => Ok(default),
    }
}

fn f64_option(options: &HashMap<String, String>, name: &str, default: f64) -> Result<f64> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| speculative_sphinx::Error::input(format!("{name} must be numeric"))),
        None => Ok(default),
    }
}

fn list_f64(
    options: &HashMap<String, String>,
    name: &str,
    default: &[f64],
) -> Result<Vec<f64>> {
    match options.get(name) {
        None => Ok(default.to_vec()),
        Some(value) => value
            .split(',')
            .map(|part| {
                part.trim()
                    .parse()
                    .map_err(|_| speculative_sphinx::Error::input(format!("{name} must be numeric")))
            })
            .collect(),
    }
}

fn list_usize(
    options: &HashMap<String, String>,
    name: &str,
    default: &[usize],
) -> Result<Vec<usize>> {
    match options.get(name) {
        None => Ok(default.to_vec()),
        Some(value) => value
            .split(',')
            .map(|part| {
                part.trim()
                    .parse()
                    .map_err(|_| speculative_sphinx::Error::input(format!("{name} must be integers")))
            })
            .collect(),
    }
}

fn print_usage() {
    println!(
        "\
speculative-sphinx — speculative decoding simulator

USAGE:
  speculative-sphinx <command> [options]

COMMANDS:
  simulate  Run one synthetic configuration
  grid      Compare draft lengths and qualities
  tree      Print tree-mask structure
  help      Show this message

OPTIONS:
  --vocab N           Vocabulary size (default: 64)
  --draft-length N    Draft tokens per step (default: 4)
  --quality F         Draft quality in [0,1] (default: 0.7)
  --temperature F     Sampling temperature (default: 1.0)
  --target-scale F    Synthetic target logit scale (default: 2.0)
  --steps N           Simulated steps (default: 1000)
  --seed N            Deterministic seed
  --qualities LIST    Grid qualities, e.g. 0.5,0.7,0.9
  --lengths LIST      Grid draft lengths, e.g. 1,2,4,8
  --depth N           Tree depth for the structural command
  --branching N       Tree branching factor

All distributions are synthetic; no model is downloaded or executed."
    );
}
