# speculative-sphinx

A speculative-decoding simulator in Rust: exact single-token rejection sampling, exact
linear-chain verification, deterministic draft-quality experiments, and a documented
prefix-tree mask. It uses synthetic distributions only; no target or draft model is
downloaded or executed.

## Why this exists

Speculative decoding is often explained with a diagram and measured with a real model.
This project isolates the probability accounting:

- draft/target acceptance ratio;
- residual resampling after rejection;
- multi-token draft chains with a bonus token on full acceptance;
- prefix-tree attention masks;
- acceptance rate, tokens per target forward, and quality/length sweeps.

## Design overview

```text
target p, draft q
      |
      v
sample x ~ q
accept with probability min(1, p[x]/q[x])
      | accepted                 | rejected
      v                          v
   emit x                 sample from normalize(max(p-q, 0))
```

For a chain of draft positions, the verifier walks positions in order. On rejection it
samples the residual at that position and stops. On full acceptance it draws one bonus
token from the target distribution for the next position.

### Tree verification

`tree::build_tree_mask` constructs the causal visibility matrix for a set of candidate
paths: candidate `j` may attend to candidate `i` when `i` is a prefix of `j`. The first
release's `verify_tree` performs a documented structural approximation using per-depth
target/draft products; it is not claimed to be exact tree-sampling equivalence. The
linear chain verifier is the exact reference.

## Build

Requirements: Rust 1.75 or newer. No external crates.

```bash
cargo build --release
cargo test
cargo run --release --bin bench
```

## Usage

```bash
# One configuration
cargo run --release -- simulate --vocab 64 --draft-length 4 --quality 0.7 \
  --steps 5000 --seed 42

# Sweep draft lengths and quality
cargo run --release -- grid --qualities 0.5,0.7,0.9 --lengths 1,2,4,8

# Print a tree-mask summary
cargo run --release -- tree --depth 3 --branching 2
```

Example output is **illustrative** and was not produced by running the code:

```text
steps=5000 draft_length=4 quality=0.700 vocab=64
accepted=14220 proposed=20000 acceptance_rate=0.7110 resampled=1340 rejected_steps=1340
emitted=24310 tokens_per_step=4.8620 target_forwards=5000 draft_forwards=20000
```

## Tests

```bash
cargo test
```

Coverage includes:

- empirical single-step marginals against the target distribution;
- residual mass and zero entries;
- full-acceptance bonus tokens;
- prefix-tree mask correctness and duplicate rejection;
- structural tree verification shape;
- acceptance improving with draft quality and deterministic seeds;
- invalid configurations.

Tests were authored but not executed in the authoring environment; no pass claim is made.

## Benchmarks

```bash
cargo run --release --bin bench
```

The benchmark runs 2,000-step simulations over quality and draft-length grids and prints
median simulation time and tokens per step as CSV. Results depend on hardware and
compiler flags and are not checked in.

## Limitations

- Synthetic independent distributions; no real language model or KV cache.
- The tree verifier is structural/approximate, not an exact tree-sampling algorithm.
- No latency model for target/draft hardware; `tokens_per_step` is an algorithmic proxy,
  not a measured speedup.
- Draft distributions are constructed by adding noise to target probabilities, not by a
  trained draft model.
- No batching, KV-cache sharing, or tokenizer.

## Future work

- Exact multi-candidate tree sampling with a coupling proof.
- Configurable target/draft latency and memory models.
- Integration with `kvlab` for KV-cache accounting.
- Real tiny target/draft models trained locally.
- Confidence intervals for acceptance rates.

## Project status

Initial implementation. Source, tests, benchmarks, and documentation were authored without
building or executing the project. CI compiles, lints, and tests on push. All example
numbers are illustrative.

## License

MIT. See [LICENSE](LICENSE).
