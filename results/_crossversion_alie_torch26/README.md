# alie leg, partial run on torch 2.6.0+cpu / flwr 1.45.0

7 of 20 runs, produced in the cloud container before the same leg was
completed on the other machine (torch 2.13.0 / flwr 1.33.0, 20/20).

These are kept ONLY as a cross-version replication check on the seeds
that both machines ran. They are NOT part of any reported table: a
partial set cannot be paired per seed across both arms, and mixing
library versions inside one table is what the session has been avoiding.

The authoritative alie results are results/atk_alie_a10_twagg (20 runs,
single machine).

Runs present here: full_verify seeds 1-4, tavs_skip seeds 1-3.
