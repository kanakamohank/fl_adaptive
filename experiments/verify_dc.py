import json, glob, statistics as st
dc, pr, cv = [], [], []
for f in glob.glob('results/atk_alie_v2_a10_twagg/**/pipeline_results.json', recursive=True):
    d = json.load(open(f))
    hist = d.get('final_trust_state', {}).get('oracle_signal_history', {})
    for rnd, clients in hist.items():
        for cid, rec in clients.items():
            if not isinstance(rec, dict): continue
            if rec.get('attack_intensity') != 1: continue
            if 'alie_dc_energy_fraction_mean' in rec:
                dc.append(rec['alie_dc_energy_fraction_mean'])
                if 'alie_perturbation_ratio' in rec: pr.append(rec['alie_perturbation_ratio'])
                if 'alie_pert_cv_mean' in rec: cv.append(rec['alie_pert_cv_mean'])
print('n armed z=1 rounds with dc metric:', len(dc))
if dc:
    print('dc median %.4f' % st.median(dc))
    print('pert_ratio median %.4f  -> rho=%.4f' % (st.median(pr), st.median(pr)**2))
    print('cv median %.4f' % st.median(cv))
    print('sigma_shared = rho*dc = %.4f' % (st.median(pr)**2 * st.median(dc)))
