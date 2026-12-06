# ESP from scratch: what a random projection is, and what it costs us

Written for someone meeting random projection for the first time. Every
number in it came from running the real code in this repository; the script
that produces them is named at the end so you can re-derive them yourself.

---

## 1. The problem ESP exists to solve

In federated learning each client trains on its own data and sends the
server an **update**: one number per model weight. Our CIFAR CNN has
**1,147,466** weights; ResNet-18 has **11,173,962**.

The server wants to ask "does this client's update look like everyone
else's?" The direct way is to compare full updates — millions of numbers per
client, every round. ESP's idea is to **compare short summaries instead**.

## 2. What a random projection actually does

Take a client's update as a long list of numbers, `x`, of length `d`.
Multiply it by a matrix `R` with `k` rows and `d` columns:

```
y = R x          y has length k,  k << d
```

`R` is filled with random numbers. That is the whole operation. `y` is the
summary.

Here is the surprising part, and it is the reason the technique exists:

> If `R` is random, then distances between vectors are **approximately
> preserved**. Two updates that were far apart in `d` dimensions stay far
> apart in `k` dimensions; two that were close stay close.

This is the **Johnson–Lindenstrauss lemma** (1984). The intuition: each row
of `R` is a random direction, and `y[i]` is how much `x` points along that
direction. Measure a shape's shadow from `k` random angles and you learn its
size fairly well, even if `k` is small and the shape lives in a million
dimensions.

**The one thing to remember:** the accuracy of the summary depends on `k`,
the number of output dimensions — **not** on `d`. Squashing 11 million
numbers is no worse than squashing 5,000, as long as you keep the same `k`.
That is what makes the method attractive at large scale.

**The price.** The error is random, and its size is roughly

```
relative error  ~  1 / sqrt(k)
```

At `k = 16` that is about 25%. At `k = 400`, about 5%. You buy accuracy with
`k`, and nothing else.

## 3. What makes ours *ephemeral* and *block-wise*

Two design choices on top of the plain idea.

**Ephemeral** — `R` is regenerated every round from a secret key
(`algo2_esp_projection.py:66`). If `R` were fixed and an attacker learned
it, they could hide a poisoned payload in `R`'s null space: a direction
where `R x = 0`, so the change is invisible in the summary while still
corrupting the model. Changing `R` every round means an attacker cannot aim
at a kernel that no longer exists next round. `null_space` is one of the two
attacks in `--attack-types`, so this is a defence against a threat we
actually test.

**Block-wise** — rather than one `R` for the whole model, each tensor
("block") gets its own. The CIFAR CNN has **10** blocks, ResNet-18 has
**62**. Each block `m` gets its own `k_m` output dimensions. The reason is
localisation: an attack that touches one layer shows up strongly in that
layer's summary instead of being diluted across the whole model.

## 4. How `k_m` is chosen — and why `target_k` does nothing

`_allocate_k_m` gives every block a floor of `k_min_per_block = 16` first,
then shares any leftover in proportion to block size. Then:

```python
self.target_k = max(target_k, self.M * self.k_min_per_block)
```

So if you ask for fewer dimensions than `blocks × 16`, you silently get
`blocks × 16`. Measured:

| model | blocks M | params d | `target_k` asked | actual Σk_m |
|---|---|---|---|---|
| `cifar_cnn` | 10 | 1,147,466 | 150 | **160** = 10×16 |
| `resnet18` | 62 | 11,173,962 | 150 | **992** = 62×16 |

`experiments/pilot_skip_comparison.py` hardcodes `target_k=150`, which is
below the floor for both models. **So that parameter has never affected any
run in this repository.** The knob that actually binds is
`k_min_per_block`. At `target_k=993` on ResNet-18 the allocator starts
working normally (k_m ranges 16–17).

Why a floor of 16 at all: the detector downstream compares `dist² / σ²`,
which behaves like `χ²(k_m)/k_m`. Its spread is `sqrt(2/k_m)`. At `k_m = 1`
that spread is 1.41 — a single squared Gaussian exceeds five times its own
mean about 2.5% of the time *by chance*. A client is flagged if **any** block
fires, so ten blocks at `k_m = 1` would false-alarm about 22% of the time
with no attacker present. At `k_m = 16` the spread is 0.354 and that goes
away. The reasoning is in the class docstring.

## 5. Now the table you asked about, line by line

| model | matrix RAM | × the model | MACs per client per round |
|---|---|---|---|
| `cifar_cnn`, Σk_m=160 | 70.0 MiB | **16.0×** | 18 M |
| `resnet18`, Σk_m=992 | 682 MiB | **16.0×** | 179 M |
| `resnet18`, `target_k=2048` | **7.56 GiB** | **181.7×** | 2,030 M |

**"Matrix RAM"** is the memory the matrices themselves occupy. `R_m` has
`k_m` rows and `d_m` columns, so it holds `k_m × d_m` numbers at 4 bytes
each. Summed over blocks:

```
matrix bytes  =  4 × Σ (k_m × d_m)
model bytes   =  4 × Σ d_m
ratio         =  average k_m
```

**That ratio is the punchline.** The matrix is always `k̄ ×` the model, at
*any* scale. It does not amortise. 16× here; a 7-billion-parameter model at
`k̄ = 16` would need roughly **450 GiB** just to hold the projection. So the
dense version of ESP is *not* the LLM-friendly thing it was described as —
it is worse in absolute terms the bigger the model gets.

**Row 3 shows why raising `target_k` is the wrong lever.** Asking for 2048
dimensions on ResNet-18 pushes the largest block's `k_m` to 253, and because
cost is `k_m × d_m` and that block has 2.36M parameters, that one block
alone costs 2.28 GiB. You pay 181.7× the model for an error that only falls
as `1/sqrt(k)` — a 1.4× accuracy gain for an 11× memory bill.

**"MACs"** is multiply-accumulate operations: `k_m × d_m` per block, the
arithmetic of the matrix multiply. Same structure, same conclusion.

## 6. The fix: a *structured* projection

The class is named *Ephemeral **Structured** Projection*, but the
implementation is `torch.normal(size=(k_m, d_m))` — a dense Gaussian table.
A dense Gaussian is the one family you **must** store to use.

A structured projection computes `R x` from a *formula* instead of a table.
The matrix is never built; it exists only as a seed.

**Count-Sketch**, which this repo now implements, is the simplest form.
Walk the input once. For each coordinate `j`:

```
y[ h(j) ]  +=  s(j) * x[j]
```

where `h(j)` picks one of the `k` output buckets at random and `s(j)` is a
random `+1` or `-1`. No matrix. One pass. Measured on the real code:

| | matrix RAM | 10 clients, 1 round |
|---|---|---|
| `cifar_cnn` dense | 70.0 MiB | 116 ms |
| `cifar_cnn` Count-Sketch | **0 MiB** | 142 ms |
| `resnet18` dense | 682 MiB | 1174 ms |
| `resnet18` Count-Sketch | **0 MiB** | 1035 ms |

Select it with `--projection-type count_sketch`. The default stays
`dense_gaussian`, because every result on disk came from it.

**Be honest about what this buys.** It is a *cost* change, not an *accuracy*
change. Distortion is set by `k_m`, not by which random family you draw
from: measured at matched `k_m`, both sit at the `sqrt(2/k_m)` floor at every
`d/k_m` ratio tested. Count-Sketch does not make the detector better. It
makes the LLM-scale claim defensible.

The other standard option is **SRHT** (subsampled randomised Hadamard
transform): multiply by random signs, run a fast Hadamard transform in
`O(d log d)`, keep `k` random rows. Also matrix-free, slightly better
constants than Count-Sketch, considerably more code.

## 7. The limit you cannot buy your way out of

At `k_m = 16`, projecting injects an error into the cosine between two
updates with standard deviation **0.0774** (CIFAR CNN, measured).

Now the signal we care about for label noise. On ten seeds,
`cosine_vs_simple_mean` separates noisy from clean clients with a per-round
gap of **+0.00017** against a within-round spread of **0.00019** — a
genuinely good detector, effect size 0.90.

The projection's noise is about **405×** the scale the signal lives on. And
since error falls only as `1/sqrt(k)`, recovering it would need

```
k_m  ≈  16 × 405²  ≈  2.4 million   per block
```

which is larger than most of the blocks. **So it is not expensive, it is
impossible.** The conclusion is structural, not a tuning failure:

> ESP is a low-pass filter on anomalies. It passes gross deviations —
> scaled updates, sign flips, null-space payloads — and erases subtle ones.
> Label noise is subtle.

Which is why the proposal is **two paths**: detect noise on the full update
the server already holds (it receives it in full regardless — ESP runs
server-side at `tavs_esp_strategy.py:1075`, so it saves no bandwidth), and
keep ESP for the gradient-attack path it was designed for.

## 8. Where to learn the maths properly

In increasing order of difficulty:

- **Blum, Hopcroft & Kannan, *Foundations of Data Science*, ch. 2** — the
  gentlest correct proof of Johnson–Lindenstrauss. Free PDF from the
  authors. Start here.
- **Vempala, *The Random Projection Method*** — short monograph, rigorous,
  covers why Gaussian entries work and what the constants are.
- **Woodruff, *Sketching as a Tool for Numerical Linear Algebra*** — the
  standard survey. Count-Sketch, SRHT, sparse JL and their guarantees; this
  is the reference for section 6.
- **Achlioptas (2003), "Database-friendly random projections"** — the paper
  that showed `±1` entries work as well as Gaussians, which is the idea
  Count-Sketch's signs come from.
- **Charikar, Chen & Farach-Colton (2002)** — the original Count-Sketch
  paper, written for streaming rather than ML, but short.

## 9. Reproducing every number here

```bash
# section 4 allocations, section 5 memory/MAC table
python3 - <<'PY'
import sys; sys.path.insert(0, '.')
from src.core.models import get_model
from src.tavs_v2.algo2_esp_projection import EphemeralStructuredProjection
for name, tk in (('cifar_cnn',150), ('resnet18',150), ('resnet18',2048)):
    b = {x['name']: x['num_params'] for x in get_model(name).structure.blocks}
    e = EphemeralStructuredProjection(target_k=tk, model_blocks=b)
    k, d = e.k_m_allocations, sum(b.values())
    mat = sum(k[x]*b[x] for x in b)
    print(name, tk, '-> M', len(b), 'd', d, 'sum k_m', sum(k.values()),
          'matrix GiB %.3f' % (mat*4/2**30), '= %.1fx model' % (mat/d))
PY

# section 6 timing, section 7 distortion
python3 src/tests/test_count_sketch_projection.py

# section 7 signal scale (needs the logged runs)
python3 experiments/analysis/oracle/analyze_signals_multi_seed.py \
    --results-dir results/sweep_a10_twagg/r40/<cfg_tag>/skip00 --arm tavs_skip
```
