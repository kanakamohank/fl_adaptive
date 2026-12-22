#!/usr/bin/env python3
r"""ONE canonical definition of what makes an experimental cell distinct.

WHY THIS FILE EXISTS. Thirteen times in this repo a field that is part of a
cell's identity was added to one script's grouping key and missed in another,
and the two scripts then disagreed about which runs belong to which arm. The
fields so far: policy/floor, theta_low, noise, rescale, detector, recall,
byzantine_fraction, bvd_reference_all_sampled -- and now attack type. Each
time the fix was to add the field to a second or third place by hand, which
is the same mistake with a longer delay.

So identity fields that are easy to get wrong live HERE, once, and the
scripts import them. `src/tests/test_cell_identity.py` asserts that every
script that groups cells agrees with this module on the same document.

Adding a new identity field: add the extractor here, add it to EVERY key that
imports from here, pin it on the filter constants in verify_claims.py, and add
a case to the cross-script test. Not one of those steps is optional.
"""


def attack_tag(cfg):
    """Canonical attack identity for a run's config dict.

    Returns a string, never None, so it is safe in a tuple key and in an
    equality filter.

    TWO THINGS THIS GETS RIGHT, both of which a naive
    `cfg["attack_types"][0]` gets wrong:

    1. NO ATTACKERS MEANS NO ATTACK. `attack_types` carries the CLI default
       (`null_space`) even in the no-attack control, where
       `byzantine_fraction` is 0.0 and not one client ever attacks. Keying on
       the raw field would make a control queued alongside an ALIE sweep
       ("null_space", 0 attackers) a different arm from a control queued
       alongside a sign_flip sweep ("sign_flip", 0 attackers), although the
       two runs are physically identical. Both collapse to "none" here.
       Measured on disk: the committed 500-round control has
       attack_types == ["null_space"] with byzantine_fraction == 0.0.

    2. ORDER MUST NOT MATTER. A run configured with two attack types is the
       same arm however the list was spelled, so the names are sorted before
       joining. A multi-type run is still its own arm, distinct from either
       single-type run, which is correct -- it is a different experiment.
    """
    if float(cfg.get("byzantine_fraction") or 0.0) == 0.0:
        return "none"
    types = cfg.get("attack_types") or []
    if isinstance(types, str):          # a config that stored it unsplit
        types = [t for t in types.split(",") if t.strip()]
    names = sorted(str(t).strip() for t in types if str(t).strip())
    return ",".join(names) if names else "none"
