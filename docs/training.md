# Training agents with reinforcement learning

This document covers `bicera-rl`: the from-scratch PPO trainer
that learns attacker and defender policies over the BICERA
symbolic simulation.

## What it learns

Each agent's job is to *build a list of `Trait`s* that maximises a
role-specific reward:

* **Attacker** — maximise the `PathogenFitness` (stealth + impact
  + malice) of the running genome as it's built, one trait at a
  time.
* **Defender** — maximise the `DefenderFitness` (utility +
  benignity − latency) of the assembled tool.

The environment is intentionally small so the prototype can train
in seconds; the action space is 15 (the canonical 15 BICERA
`Trait` variants) and the state is a 4-dimensional vector encoding
the last 3 chosen traits and the running genome length.

## PPO hyperparameters

Default values in `bicera_rl::PpoConfig`:

| Knob | Default | What it does |
|---|---|---|
| `rollout_len` | 256 | Transitions per rollout |
| `num_epochs` | 4 | PPO update passes per rollout |
| `minibatch_size` | 32 | Minibatch size within an epoch |
| `gamma` | 0.99 | Discount factor |
| `lambda` | 0.95 | GAE λ |
| `clip_epsilon` | 0.2 | PPO clip ratio |
| `value_coef` | 0.5 | Value-loss coefficient |
| `entropy_coef` | 0.01 | Entropy-bonus coefficient |
| `learning_rate` | 1e-3 | Adam learning rate |
| `fd_eps` | 1e-4 | Finite-difference ε |

## Algorithm

We implement a textbook PPO with three subtleties worth calling
out:

1. **Symmetric finite-difference gradients** — the trainer
   estimates `∂L/∂θ_i ≈ (L(θ + ε e_i) − L(θ − ε e_i)) / (2ε)`.
   The network is small (a few hundred parameters) so this is
   tractable on commodity hardware. For larger networks, replace
   the gradient estimator with an autodiff-based one.
2. **Clipped surrogate objective** — the standard
   `min(ratio · adv, clip(ratio, 1−ε, 1+ε) · adv)`.
3. **Shannon-entropy bonus** — `−Σ p log p`, weighted by
   `entropy_coef`, to keep exploration alive.

## Why not Burn?

The plan called for Burn. At the time of writing Burn 0.13 had a
bincode compatibility break with the latest `bincode` release, so
the crate wouldn't compile in this environment. Rather than pin to
an older Burn (and accumulate dependency-rot), the trainer is
implemented in pure Rust. The `PolicyNet` trait is shaped to match
Burn's `Module` interface, so a future swap is a single file.

For the prototype the trainer is **headless** — `bicera-rl` has no
web UI of its own. The web UI lives in `ui/` and is served by
`bicera-server` (`bicera serve`).

## Mapping from MITRE techniques to env states

`bicera-datasets` ships a hand-curated mapping of ~30 MITRE
ATT&CK techniques and ~30 MITRE D3FEND techniques to BICERA
`Trait` fingerprints (a weighted bag of traits). The fingerprint
is *not* a training target — it's the *prior* the agents are
expected to converge to. To bootstrap an agent from a specific
technique:

```rust
use bicera_datasets::load_attack_techniques;
use bicera_rl::NetConfig;

let techniques = load_attack_techniques();
let t1486 = techniques.iter().find(|t| t.id == "T1486").unwrap();
// Realise the fingerprint as a genome (top-5 traits by weight).
let g = t1486.fingerprint.to_genome(bicera_core::GenomeId(1), 5, "T1486")?;
// Use g as the initial seed for a single-env training run.
```

## CLI

```bash
# Train an attacker headlessly, save to ./models/attacker.bin.json
bicera train --role attacker --episodes 32 --out-dir models

# Same for the defender
bicera train --role defender --episodes 32 --out-dir models
```

## API

```bash
# Start training, get a job id
curl -X POST -H 'content-type: application/json' \
     -d '{"role":"attacker","episodes":32}' \
     http://localhost:8080/api/train

# Poll status
curl http://localhost:8080/api/train/<job_id>
```

Live progress arrives on the WebSocket:

```text
→ { "kind": "training_progress", "job_id": "...", "episode": 0, "mean_return": 0.3, ... }
→ { "kind": "training_completed", "job_id": "...", "checkpoint_path": "models/attacker.bin.json" }
```

## Upgrading to a real autodiff backend

The PPO trainer's `update_minibatch` is the only place that
relies on the finite-difference estimator. To plug in Burn:

1. Add `burn`, `burn-ndarray`, `burn-optim` to `bicera-rl/Cargo.toml`.
2. Define a Burn `Module` whose forward returns
   `(policy_logits, value)` — see `net::PolicyNet` for the shape
   to match.
3. In `update_minibatch`, replace the FD loop with a `loss.backward()`
   pass plus a `optim.step()`.

The buffer, GAE, sampling, and event emission don't change.

## Caveats

* The current trainer's `mean_return` is 0.0 for a rollout that
  doesn't see a terminal step in the rollout window. For the
  prototype we accept this — it doesn't affect the *direction* of
  learning, only the diagnostic number.
* Training is single-process. For parallel data collection, see
  the swarm crate (a future version of `bicera-rl` can drive
  multiple `BiceraEnv` instances from one trainer).
* The defensive-leaning `GenomeAssemblyEnv` reuses the attacker's
  fitness function for its inner scoring. A future PR can split
  this out and have the defender optimise `DefenderFitness`
  directly.
