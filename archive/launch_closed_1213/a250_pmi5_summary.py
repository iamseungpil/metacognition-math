"""a250 (12-05) CPU summary of eval/a250_pmi5/*__on_base5.npz (same text = the base model's 5-set test solutions, scored by each model).
Same statistics as paper/figures/figs_1106.py (fig_pmi, fig_example c; helpers copied: _boot_bins, _spearman_boot) and a132 by_class:
  pmi_decile_dH : entropy change by PMI decile, tokens with cls > 0 and H_base >= .05, decile edges from the RLBT npz (fig:pmi b)
  offset_dH     : entropy change by 128-token offset bin, -1024..2047 around the first boxed answer (fig:pmi a; pre = before the box)
  pre_dH / post_dH : mean entropy change before / after the first answer (pooled tokens)
  spearman_sig_dlogp : rank correlation of teacher signal -PMI with log p(model) - log p(base), all window tokens (fig:example c)
  by_class      : PMI under base vs under the model (pmi_run), per token class ('leans less'); from the a132 json
Intervals resample problems (400 draws, seed 0). Runs safely while some npz are still missing.  -> eval/a250_pmi5/summary.json"""
import glob, json, os
import numpy as np

D = "/hdd_data/seungpil/scratch/eval/a250_pmi5"; REF = "f_TdecayB0r_s3_step20"; HMIN = 0.05; WB = 128; NB = (1024 + 2048) // WB


def _boot_bins(pid, b, v, nb, B=400, seed=0):
    rng = np.random.default_rng(seed)
    up, inv = np.unique(pid, return_inverse=True); P = len(up)
    Sm = np.zeros((P, nb)); Nn = np.zeros((P, nb))
    np.add.at(Sm, (inv, b), v); np.add.at(Nn, (inv, b), 1)
    m = Sm.sum(0) / np.maximum(Nn.sum(0), 1); bs = []
    for _ in range(B):
        ix = rng.integers(0, P, P); bs.append(Sm[ix].sum(0) / np.maximum(Nn[ix].sum(0), 1))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return m, lo, hi, Nn.sum(0)


def _rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind='stable')] = np.arange(len(x)); return r


def _spearman_boot(pid, x, y, B=400, seed=0):
    rx, ry = _rank(x), _rank(y); up, inv = np.unique(pid, return_inverse=True); P = len(up)
    st = np.zeros((P, 6))
    for j, a in enumerate((np.ones_like(rx), rx, ry, rx * rx, ry * ry, rx * ry)): np.add.at(st[:, j], inv, a)
    def corr(s):
        n, sx, sy, sxx, syy, sxy = s
        return (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
    rng = np.random.default_rng(seed); bs = [corr(st[rng.integers(0, P, P)].sum(0)) for _ in range(B)]
    return corr(st.sum(0)), *np.percentile(bs, [2.5, 97.5])


R = lambda a: [round(float(x), 4) for x in a]
files = {os.path.basename(f).split("__on_base5")[0]: f for f in sorted(glob.glob(f"{D}/*__on_base5.npz"))}
out = {"_doc": __doc__, "ref_for_deciles": REF, "runs": {}}
if files:
    z0 = np.load(files.get(REF, next(iter(files.values()))), allow_pickle=True); k0 = (z0["cls"] > 0) & (z0["H_base"] >= HMIN)
    edges = np.quantile(z0["pmi"][k0], np.linspace(0, 1, 11)); out["pmi_decile_edges"] = R(edges)
    for run, f in files.items():
        z = np.load(f, allow_pickle=True); k = z["cls"] > 0
        kc = k & (z["H_base"] >= HMIN); db = np.clip(np.searchsorted(edges, z["pmi"][kc], side="right") - 1, 0, 9)
        m, lo, hi, n = _boot_bins(z["pid"][kc], db, z["dH"][kc], 10)
        off = np.concatenate([z["pre_off"].astype(int), z["off"][k].astype(int)]); dH = np.concatenate([z["pre_dH"], z["dH"][k]])
        pid = np.concatenate([z["pre_pid"], z["pid"][k]]); sel = (off >= -1024) & (off < 2048)
        mo, loo, hio, no = _boot_bins(pid[sel], ((off[sel] + 1024) // WB).astype(int), dH[sel], NB)
        rho, rlo, rhi = _spearman_boot(z["pid"], -z["pmi"], z["dlogp"])
        js = json.load(open(f.replace(".npz", ".json")))
        out["runs"][run] = dict(n_tokens=int(len(z["pmi"])), n_problems=int(len(np.unique(z["pid"]))),
                                pmi_decile_dH=dict(mean=R(m), lo=R(lo), hi=R(hi), n=R(n)),
                                offset_dH=dict(x=R(-1024 + WB * (np.arange(NB) + 0.5)), mean=R(mo), lo=R(loo), hi=R(hio), n=R(no)),
                                pre_dH=round(float(z["pre_dH"].mean()), 4) if len(z["pre_dH"]) else None, post_dH=round(float(z["dH"][k].mean()), 4),
                                spearman_sig_dlogp=[round(float(rho), 4), round(float(rlo), 4), round(float(rhi), 4)], by_class=js.get("by_class"))
        print(f"{run:32s} rho {rho:.3f} [{rlo:.3f},{rhi:.3f}] pre_dH {out['runs'][run]['pre_dH']} post_dH {out['runs'][run]['post_dH']} "
              f"dH top-decile {m[-1]:.3f}", flush=True)
    json.dump(out, open(f"{D}/summary.json", "w"), indent=1)
    print("wrote", f"{D}/summary.json")
else:
    print("[a250_pmi5_summary] no npz yet")
