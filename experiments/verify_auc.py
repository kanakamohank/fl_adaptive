import json, glob
atk, hon = [], []
for f in glob.glob('results/atk_alie_v2_a10_twagg/**/pipeline_results.json', recursive=True):
    d = json.load(open(f))
    hist = d.get('final_trust_state', {}).get('oracle_signal_history', {})
    for rnd, clients in hist.items():
        for cid, rec in clients.items():
            if not isinstance(rec, dict): continue
            z = rec.get('bvd_max_z')
            if z is None: continue
            if rec.get('attack_intensity') == 1: atk.append(z)
            elif not rec.get('is_attacker'): hon.append(z)
n = 0; tot = len(atk)*len(hon)
for a in atk:
    n += sum(1 for h in hon if a > h) + 0.5*sum(1 for h in hon if a == h)
print('n_attacker_z1=%d n_honest=%d AUC=%.4f' % (len(atk), len(hon), n/tot))
