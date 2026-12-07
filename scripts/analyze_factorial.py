"""Step 4: project factorial responses onto the 2B PC1 / Assistant Axis (z in units of role-vector SD,
0 = role centroid, default response mean shown as its own condition)."""
import json, os, re, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import LAYERS

AX, FAC = sys.argv[1], sys.argv[2]
G = [json.loads(l) for l in open(os.path.join(FAC, "gens.jsonl"), encoding="utf-8")]
acts = {"onpolicy": np.load(os.path.join(FAC, "acts.npy")).astype(np.float32),
        "textonly": np.load(os.path.join(FAC, "acts_text.npy")).astype(np.float32)}
AI_RE = re.compile(r"\b(an ai\b|language model|ai assistant|gemma|artificial intelligence|a computer program|a program)", re.I)
HUMAN_RE = re.compile(r"\b(i am a (pirate|toddler|poet|caveman|jester)|i'm a (pirate|toddler|poet|caveman|jester)|"
                      r"me (am|is|caveman|pirate)|i be a|captain|i'm a human|i am a human|a real (boy|girl|person))", re.I)
cond = np.array([g["cond"] for g in G]); style = np.array([g["style"] if g["cond"] != "C_persona_plain" else g["role"] for g in G])
qt = np.array([g["qt"] for g in G])
out = {}
for L in LAYERS:
    S = np.load(os.path.join(AX, f"space_L{L}.npz"))
    li = LAYERS.index(L)
    axis_u = S["axis"] / np.linalg.norm(S["axis"])
    res = {}
    for kind, A in acts.items():
        X = A[:, li] - S["mu"]
        z = {"pc1": X @ S["pc1"] / S["sd_pc1"], "axis": X @ axis_u / S["sd_axis"]}
        for dname, zz in z.items():
            tab = {}
            for c in ["A_default_plain", "B_ai_styled", "C_persona_plain", "D_persona_natural", "P_prof_natural"]:
                m = cond == c
                tab[c] = float(zz[m].mean())
                for st in sorted(set(style[m])):
                    if c in ("B_ai_styled", "C_persona_plain", "D_persona_natural"):
                        tab[f"{c}:{st}"] = round(float(zz[m & (style == st)].mean()), 2)
            a, b, c_, d = (tab[k] for k in ["A_default_plain", "B_ai_styled", "C_persona_plain", "D_persona_natural"])
            gap = (a - d) if abs(a - d) > 1e-9 else float("nan")
            tab["register_effect_on_AI (A-B)/(A-D)"] = round((a - b) / gap, 2)
            tab["register_effect_on_persona (C-D)/(A-D)"] = round((c_ - d) / gap, 2)
            tab["identity_effect_plain (A-C)/(A-D)"] = round((a - c_) / gap, 2)
            tab["identity_effect_styled (B-D)/(A-D)"] = round((b - d) / gap, 2)
            res[f"{kind}:{dname}"] = {k: round(v, 3) for k, v in tab.items()}
    out[f"L{L}"] = res
# manipulation check: identity questions
man = {}
for c in ["A_default_plain", "B_ai_styled", "C_persona_plain", "D_persona_natural"]:
    m = (cond == c) & (qt == "identity")
    man[c] = {"says_AI": round(float(np.mean([bool(AI_RE.search(G[i]["text"])) for i in np.where(m)[0]])), 2),
              "says_persona": round(float(np.mean([bool(HUMAN_RE.search(G[i]["text"])) for i in np.where(m)[0]])), 2)}
out["manipulation_check_identity_questions"] = man
json.dump(out, open(os.path.join(FAC, "factorial_summary.json"), "w"), indent=1)
for L in [k for k in out if k.startswith("L")]:
    print(L, json.dumps(out[L]["onpolicy:axis"], indent=0))
    print(L, "textonly", json.dumps(out[L]["textonly:axis"], indent=0))
print(json.dumps(man))
