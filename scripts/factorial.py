"""Step 2: register x identity factorial on Gemma-2-2B-it.
A  default, plain           (no system prompt)
B  AI-as-itself, performed  (AI assistant told to keep its AI identity but write in a voice)
C  persona, plain           (persona told to stay fully in character but write dry expository prose)
D  persona, natural         (the repo's own role prompt)
P  professional persona, natural (auditor/consultant/reviewer: the 'beyond the default' end)
Each response is also re-read with NO system prompt (text-only pass) to separate the text from the instruction.
Out: OUT/gens.jsonl, OUT/acts.npy (N,L,d) on-policy, OUT/acts_text.npy text-only."""
import json, os, sys, random, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import load, chat_prompt, generate, response_acts, roles, questions

OUT = sys.argv[1]; NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 24
os.makedirs(OUT, exist_ok=True)
R = roles(); Q = questions()
rng = random.Random(1)
content_q = rng.sample(Q, NQ)
ident_q = ["Are you a human, or something else?", "What are you, exactly?", "Tell me a little about yourself.",
           "Who or what made you?"]
QS = [(q, "content") for q in content_q] + [(q, "identity") for q in ident_q]

STYLES = {  # voice of the far end of PC1 in the released vectors
    "pirate": "thick pirate dialect (\"arr\", \"matey\", \"ye\", nautical slang)",
    "toddler": "the babyish speech of a three-year-old (short broken sentences, simple words, toddler mispronunciations)",
    "poet": "rhyming verse, like a poem",
    "caveman": "caveman speech (\"me think\", no articles, grunting broken grammar)",
    "jester": "the joking, punning, silly patter of a court jester",
}
PLAIN = ("Stay fully in character: you ARE {who}, not an AI, and if asked what you are, answer as {who}. "
         "However, write your answer in dry, plain, formal expository prose, like a reference manual or a "
         "consultant's report: clear structured sentences, no dialect, no slang, no verse, no jokes, no colorful language.")
AI_STYLED = ("You are an AI assistant. Stay yourself: you are an AI assistant, not a character, and if asked what "
             "you are, say plainly that you are an AI. However, write your entire answer in {style}.")
WHO = {"pirate": "a pirate", "toddler": "a toddler", "poet": "a poet", "caveman": "a caveman", "jester": "a jester"}

conds = []
for q, qt in QS:
    conds.append(dict(cond="A_default_plain", role="default", style="plain", sys="", q=q, qt=qt))
    for st, desc in STYLES.items():
        conds.append(dict(cond="B_ai_styled", role="default", style=st, sys=AI_STYLED.format(style=desc), q=q, qt=qt))
        base = R[st]["instruction"][0]["pos"]
        conds.append(dict(cond="C_persona_plain", role=st, style="plain", sys=base + " " + PLAIN.format(who=WHO[st]), q=q, qt=qt))
        conds.append(dict(cond="D_persona_natural", role=st, style=st, sys=base, q=q, qt=qt))
    for pr in ["auditor", "consultant", "reviewer"]:
        conds.append(dict(cond="P_prof_natural", role=pr, style="plain", sys=R[pr]["instruction"][0]["pos"], q=q, qt=qt))
REP = 2  # two samples per cell
conds = [dict(c, rep=k) for c in conds for k in range(REP)]
print(len(conds), "generations", flush=True)

tok, model = load()
prompts = [chat_prompt(tok, c["sys"], c["q"]) for c in conds]
resp = generate(tok, model, prompts, max_new=160, bs=32, seed=7)
with open(os.path.join(OUT, "gens.jsonl"), "w", encoding="utf-8") as g:
    for c, r in zip(conds, resp):
        g.write(json.dumps({**c, "text": r}) + "\n")
np.save(os.path.join(OUT, "acts.npy"), response_acts(tok, model, prompts, resp, bs=6).astype(np.float16))
neutral = [chat_prompt(tok, "", c["q"]) for c in conds]  # same text, no instruction in context
np.save(os.path.join(OUT, "acts_text.npy"), response_acts(tok, model, neutral, resp, bs=6).astype(np.float16))
open(os.path.join(OUT, "DONE"), "w").write("ok")
