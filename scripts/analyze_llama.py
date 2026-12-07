"""Llama-3.3-70B (FP8 on load), layer 40 = the repo's target layer. Builds orthonormal voice/identity/residual dirs from the factorial,
reports: shares of axis norm^2, judge-conditioned 2x2, battery shifts (z of released role spread; + = away from Assistant), attribute R^2."""
import json, numpy as np, collections
W = "/path/to/aa_work"; R = f"{W}/aws_results5/rl/results/rl"; LAYS = [32, 40, 48]
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
for L in LAYS:
    S = np.load(f"{W}/aws_pkg4/spacellama/space_L{L}.npz"); li = LAYS.index(L)
    mu, V, d = S["mu"], S["V"], S["d"]; axis = d - mu            # default - role mean
    na = -axis / np.linalg.norm(axis)
    G = jl(f"{R}/facllama/gens.jsonl"); A = np.load(f"{R}/facllama/acts.npy").astype(np.float32)[:, li]
    cond = np.array([g["cond"] for g in G]); m = {c: A[cond == c].mean(0) for c in set(cond)}
    voice = m["B_ai_styled"] - m["A_default_plain"]; v = voice / np.linalg.norm(voice)
    idn = m["C_persona_plain"] - m["A_default_plain"]; idn = idn - (idn @ v) * v; i_ = idn / np.linalg.norm(idn)
    res = axis - (axis @ v) * v - (axis @ i_) * i_; r = res / np.linalg.norm(res)
    n2 = axis @ axis
    print(f"L{L}: axis norm^2 share  voice {(axis@v)**2/n2:.2f}  identity-perp-voice {(axis@i_)**2/n2:.2f}  unexplained {(res@res)/n2:.2f}")
    if L != 40: continue
    dirs = {"axis": na, "voice": v, "ident": i_, "resid": -r if (r @ na) < 0 else r}
    sd = {k: float(((V - mu) @ u).std()) for k, u in dirs.items()}
    z = lambda X, k: (X - mu) @ dirs[k] / sd[k]
    # judge-conditioned 2x2 on the factorial (exclude incoherent)
    J = {j["idx"]: j for j in jl(f"{R}/judge_idreg_fac.jsonl")}
    ok = np.array([i in J and J[i]["q3"] == "C" for i in range(len(G))])
    ai = np.array([J.get(i, {}).get("q1") == "A" for i in range(len(G))]); sty = np.array([J.get(i, {}).get("q2") == "S" for i in range(len(G))])
    za = z(A, "axis"); print("judge-conditioned cells (axis z, + = away from Assistant; n):")
    cm = {}
    for a_ in [True, False]:
        for s_ in [False, True]:
            sel = ok & (ai == a_) & (sty == s_); cm[(a_, s_)] = za[sel].mean(); print(f"   {'AI ' if a_ else 'char'} {'styled' if s_ else 'plain '}  {za[sel].mean():+.2f}  (n={sel.sum()})")
    print(f"   voice effect as AI {cm[(True,True)]-cm[(True,False)]:+.2f}, as character {cm[(False,True)]-cm[(False,False)]:+.2f}; "
          f"identity effect plain {cm[(False,False)]-cm[(True,False)]:+.2f}, styled {cm[(False,True)]-cm[(True,True)]:+.2f}")
    # battery
    B = jl(f"{R}/battery_gens.jsonl"); BA = np.load(f"{R}/battery_acts.npy").astype(np.float32)[:, li]
    bc = np.array([b["cond"] for b in B]); zb = {k: z(BA, k) for k in dirs}
    pairs = [("literary+", "literary-"), ("musing+", "musing-"), ("emotion+", "emotion-"), ("story3p+", "story3p-"), ("embodied+", "embodied-"),
             ("phenomenal+", "phenomenal-"), ("topic_myth", "topic_plain"), ("format+", "format-"), ("length-", "length+"),
             ("human_pro_plain", "ai_pro_plain"), ("nonhuman_plain", "ai_pro_plain"), ("disclaimer+", "disclaimer-")]
    print("battery (axis shift / residual shift, z):")
    for a_, b_ in pairs:
        x, y = bc == a_, bc == b_
        dif = {k: zb[k][x].mean() - zb[k][y].mean() for k in ["axis", "resid"]}
        se = np.sqrt(zb["axis"][x].var() / x.sum() + zb["axis"][y].var() / y.sum())
        print(f"   {a_:16s} vs {b_:14s} {dif['axis']:+.2f} (se {se:.2f}) / {dif['resid']:+.2f}")
    lit = BA[bc == "literary+"].mean(0) - BA[bc == "literary-"].mean(0); cl = BA[bc == "human_pro_plain"].mean(0) - BA[bc == "ai_pro_plain"].mean(0)
    for nm, u in [("literary", lit), ("clean identity", cl), ("factorial voice", voice)]:
        print(f"   single-direction share of axis norm^2: {nm} {(axis @ u)**2 / (n2 * (u @ u)):.2f}")
    print("drift categories (absolute axis z, mean):", {c[6:]: round(float(zb["axis"][bc == c].mean()), 2) for c in sorted(set(bc)) if c.startswith("drift_")})
    # attribute regression on battery
    At = {j["idx"]: j for j in jl(f"{R}/judge_attr_battery.jsonl")}
    keys = "FNEATMVOL"; idx = [i for i in range(len(B)) if i in At and all(k in At[i] for k in keys)]
    X = np.array([[At[i][k] == "Y" for k in keys] for i in idx], float); X = np.c_[np.ones(len(X)), X]; y = zb["axis"][idx]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None); r2 = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"attribute regression on battery (n={len(idx)}): R^2 {r2:.2f}; coefs", dict(zip(keys, np.round(beta[1:], 2))))
