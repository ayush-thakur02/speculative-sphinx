# speculative-sphinx correctness notes

## 1. Single-token rejection sampling

Given a target distribution `p` and draft distribution `q`:

1. Sample `x ~ q`.
2. Accept with probability `min(1, p[x] / q[x])`.
3. On rejection, sample from

```text
r(y) = max(p[y] - q[y], 0) / sum_z max(p[z] - q[z], 0)
```

Claim: the marginal output distribution is `p`.

Proof sketch: condition on acceptance. The accepted mass at `y` is
`q[y] * min(1, p[y]/q[y]) = min(q[y], p[y])`. The rejected mass is
`1 - sum_y min(p[y], q[y]) = sum_y max(p[y] - q[y], 0)`. Multiplying the residual by the
rejection probability adds exactly `max(p[y] - q[y], 0)`. The total is
`min(p[y], q[y]) + max(p[y] - q[y], 0) = p[y]`.

The implementation validates both distributions and rejects zero-probability draft
samples.

## 2. Linear chain

For draft positions `1..L`, each position has a target distribution `p_t` and draft
distribution `q_t` conditioned on the accepted prefix. The verifier:

1. Samples `x_t ~ q_t`.
2. Accepts with `min(1, p_t[x_t] / q_t[x_t])`.
3. On rejection, samples the residual at position `t` and stops.
4. If all `L` positions accept, samples one additional token from the target at `L+1`.

This is the standard speculative sampling loop. The returned token sequence is a prefix of
a sample from the target model, and the expected number of tokens per target verification
is `1 + sum_t product_{i<=t} acceptance_i`.

## 3. Acceptance rate

For a position, the expected acceptance probability is

```text
sum_y min(p[y], q[y]) = 1 - TV(p, q)
```

where `TV` is total variation distance. A draft closer to the target has a higher
acceptance rate. The simulator's `acceptance_rate` is the empirical accepted proposals
divided by proposed drafts.

## 4. Synthetic distributions

The simulator builds target logits from Gaussian noise and a temperature. Draft
probabilities are target probabilities plus Gaussian noise scaled by
`(1 - draft_quality) * 3`, clamped and renormalized. This is a controlled proxy for a
trained draft model; it is not a model.

## 5. Tree mask

For candidate paths `c_i`, the mask is

```text
mask[j][i] = true  iff  c_i is a prefix of c_j (including equality)
```

Thus candidate `j` may attend to its own prefix nodes. The mask is validated for empty
candidates and duplicates.

The first-release `verify_tree` uses per-depth target/draft products and a Bernoulli test
over candidates in order. It is a structural simulation, not a proof of exact tree
sampling. Exact tree verification is listed as future work.

## 6. Simulation metrics

- `proposed`: number of draft tokens attempted.
- `accepted`: number of draft tokens accepted.
- `emitted`: accepted tokens plus residual/bonus tokens.
- `tokens_per_step`: emitted / verification steps.
- `estimated_speedup`: currently the same algorithmic proxy as tokens per step, not a
  wall-clock measurement.
- `target_forwards`: one target verification per step.
- `draft_forwards`: draft length per step.

## 7. Limitations

- No real model, KV cache, or hardware latency.
- Tree verification is approximate and documented as such.
- Draft quality is a synthetic noise parameter, not a trained distribution.
- No batching or sequence-level cache reuse.
