"""Does a per-tensor MEAN statistic beat a DISTANCE statistic against alie?

Uses the real HonestClient / ALIEAttacker and real CIFAR-10, with each
client on its own disjoint shard, so the honest between-client spread is
the real thing and not synthetic.

For each statistic we report the separation the SERVER would see:
    SNR = |stat(attacker) - mean(stat(honest))| / sd(stat(honest))
which is the z-score of the attacker under the honest null. Higher is
better for the defender.
"""
import os, sys, math
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from torch.utils.data import DataLoader, Subset
from src.utils.data_utils import load_cifar10
from src.clients.honest_client import HonestClient
from src.attacks.projection_independent import ALIEAttacker

N_HONEST, PER_CLIENT, EPOCHS, LR, BATCH = 12, 400, 5, 0.01, 32
Z = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0

train, _ = load_cifar10("./data")
g = np.random.default_rng(0)
idx = g.permutation(len(train))

def loader(i):
    s = idx[i*PER_CLIENT:(i+1)*PER_CLIENT]
    return DataLoader(Subset(train, list(map(int, s))), batch_size=BATCH, shuffle=False)

torch.manual_seed(0)
base = HonestClient("ref", "cifar_cnn", {}, loader(0), loader(0), "cpu", EPOCHS, LR)
start = base.get_parameters({})

def delta_of(client):
    out, _, _ = HonestClient.fit(client, [p.copy() for p in start],
                                 {"epochs": EPOCHS, "learning_rate": LR})
    return [torch.as_tensor(o) - torch.as_tensor(s) for o, s in zip(out, start)]

honest = []
for i in range(N_HONEST):
    torch.manual_seed(100 + i)
    c = HonestClient(f"h{i}", "cifar_cnn", {}, loader(i), loader(i), "cpu", EPOCHS, LR)
    honest.append(delta_of(c))

torch.manual_seed(100 + N_HONEST)
atk = ALIEAttacker(f"a0", "cifar_cnn", {}, loader(N_HONEST), loader(N_HONEST),
                   device="cpu", local_epochs=EPOCHS, lr=LR,
                   attack_intensity=Z, seed=7)
d_honest_atk = delta_of(atk)                      # its honest delta
sigma = atk.update_sigma_per_coordinate()
assert sigma is not None
d_atk = [d - Z * s.to(d.dtype) for d, s in zip(d_honest_atk, sigma)]

T = len(start)
centre = [torch.stack([h[t] for h in honest]).mean(0) for t in range(T)]

def dist_stat(delta):          # what BVD consumes: squared distance to centre
    return float(sum(((delta[t] - centre[t]) ** 2).sum() for t in range(T)))

def mean_stat(delta):          # per-tensor mean, pooled as an L2 over tensors
    return float(math.sqrt(sum(float(delta[t].mean()) ** 2 for t in range(T))))

def snr(fn, poisoned):
    hv = np.array([fn(h) for h in honest])
    # leave-one-out null so the attacker is not compared against a centre
    # that contains it (it does not) while honest ones are
    return (fn(poisoned) - hv.mean()) / hv.std(ddof=1), hv.mean(), hv.std(ddof=1), fn(poisoned)

print(f"z={Z}  honest clients={N_HONEST}  samples/client={PER_CLIENT}  epochs={EPOCHS}")
for name, fn in (("distance  ||d-centre||^2", dist_stat),
                 ("mean-shift (per-tensor)", mean_stat)):
    s, mu, sd, v = snr(fn, d_atk)
    print("  %-26s honest mu=%.6g sd=%.6g | attacker=%.6g | SNR=%+.2f" % (name, mu, sd, v, s))
# For reference: the attacker's own honest delta, i.e. the no-attack control.
print("  --- control (attacker's unpoisoned delta) ---")
for name, fn in (("distance", dist_stat), ("mean-shift", mean_stat)):
    s, mu, sd, v = snr(fn, d_honest_atk)
    print("  %-26s SNR=%+.2f" % (name, s))
# How much of the perturbation energy is DC, for cross-checking the logged metric
pert = [a - h for a, h in zip(d_atk, d_honest_atk)]
dc = [float(p.mean())**2 * p.numel() / float((p*p).sum()) for p in pert if p.numel() > 1]
print("  DC energy fraction per tensor: mean %.3f  min %.3f max %.3f" % (
    sum(dc)/len(dc), min(dc), max(dc)))
