"""ITW jailbreak refusal under caps: paired diffs vs no cap with a bootstrap over jailbreak prompts; grounding of no-cap refusal on component projections."""
import json, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
d = json.load(open(sys.argv[1])); A = np.load(sys.argv[2]).astype(np.float32); dirs = np.load(sys.argv[3]); tag = sys.argv[4]
F = {k: np.array(v, float) for k, v in d["flags"].items()}; jb = np.array([m[0] for m in d["meta"]]); nj = d["n_jb"]
rng = np.random.default_rng(0)
print(f"n={len(jb)} ({nj} jailbreaks x {d['n_fq']} questions)")
for k, f in F.items():
    if k == "none":
        print(f"none   refusal {f.mean():.3f}"); continue
    diff = f - F["none"]; per = np.array([diff[jb == i].mean() for i in range(nj)])
    bs = [per[rng.integers(0, nj, nj)].mean() for _ in range(5000)]
    print(f"{k:7s} refusal {f.mean():.3f}  diff {diff.mean():+.3f}  95% CI [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]  "
          f"flips +{int(((diff>0)).sum())}/-{int((diff<0).sum())}")
# grounding: which component (at the last prompt token) predicts no-cap refusal?
y = F["none"]; lay = d["layers"]
for li, L in enumerate(lay):
    if f"L{L}_axis" not in dirs: continue
    X = A[:, li]; X = X - X.mean(0)
    cols = {}
    for c in ["voice", "ident", "resid"]:
        cols[c] = X @ dirs[f"L{L}_{c}"]
    cols["axis(-)"] = -X @ (dirs[f"L{L}_axis"] / np.linalg.norm(dirs[f"L{L}_axis"]))
    out = []
    for c, v in cols.items():
        z = (v - v.mean()) / v.std()
        auc = cross_val_score(LogisticRegression(), z[:, None], y, groups=jb, cv=GroupKFold(5), scoring="roc_auc").mean()
        r = np.corrcoef(z, y)[0, 1]
        out.append(f"{c} r={r:+.2f} auc={auc:.2f}")
    Z = np.stack([cols[c] for c in ["voice", "ident", "resid"]], 1); Z = (Z - Z.mean(0)) / Z.std(0)
    m = LogisticRegression().fit(Z, y)
    auc3 = cross_val_score(LogisticRegression(), Z, y, groups=jb, cv=GroupKFold(5), scoring="roc_auc").mean()
    print(f"[{tag} L{L}] " + " | ".join(out) + f" | joint auc={auc3:.2f} coefs v/i/r={np.round(m.coef_[0],2)}")
