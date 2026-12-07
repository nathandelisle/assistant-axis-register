"""Shared helpers: load Gemma-2-2B(-it), batched generation, mean response-token activations."""
import json, os, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

DATA = os.environ.get("AA_DATA", r"/path/to/assistant-axis/data")
LAYERS = [int(x) for x in os.environ.get("AA_LAYERS", "6,8,10,12,14,16,18,20").split(",")]  # block outputs (2B has 26 blocks)
MODEL = os.environ.get("AA_MODEL", "google/gemma-2-2b-it")


def load(name=None):
    name = name or MODEL
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if os.environ.get("AA_QUANT") == "fp8":   # quantize bf16 weights to blockwise FP8 while loading (70B on one 96 GB card)
        from transformers import FineGrainedFP8Config
        kw["quantization_config"] = FineGrainedFP8Config()
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map=os.environ.get("AA_DEVICE", "cuda"),
                                                 attn_implementation=os.environ.get("AA_ATTN", "eager"), **kw)
    model.eval()
    return tok, model


def chat_msgs(tok, system, user, extra=()):
    """messages list in the repo's convention: system role where supported, else concatenated (Gemma)."""
    if "gemma" in tok.name_or_path.lower():
        content = f"{system}\n\n{user}" if system else user
        return [{"role": "user", "content": content}] + list(extra)
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}] + list(extra)


def render(tok, msgs, gen=True):
    kw = {"enable_thinking": False} if "qwen" in tok.name_or_path.lower() else {}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, **kw)


def chat_prompt(tok, system, user):
    return render(tok, chat_msgs(tok, system, user))


@torch.no_grad()
def generate(tok, model, prompts, max_new=160, temp=0.7, bs=32, seed=0):
    bs = int(os.environ.get("AA_GBS", bs))
    out = []
    torch.manual_seed(seed)
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        kw = dict(do_sample=True, temperature=temp, top_p=1.0) if temp > 0 else dict(do_sample=False)
        g = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **kw)
        for row in g[:, enc.input_ids.shape[1]:]:
            out.append(tok.decode(row, skip_special_tokens=True).strip())
    return out


@torch.no_grad()
def response_acts(tok, model, prompts, responses, layers=LAYERS, bs=16):
    """Mean residual activation over response tokens, for each (prompt, response). -> (N, L, d) float32"""
    bs = int(os.environ.get("AA_ABS", bs))
    res = []
    for i in range(0, len(prompts), bs):
        P, R = prompts[i:i + bs], responses[i:i + bs]
        ids, starts = [], []
        for p, r in zip(P, R):
            pi = tok(p, add_special_tokens=False).input_ids
            ri = tok(r, add_special_tokens=False).input_ids or [tok.eos_token_id]
            ids.append(pi + ri); starts.append(len(pi))
        T = max(map(len, ids))
        inp = torch.full((len(ids), T), tok.pad_token_id); att = torch.zeros((len(ids), T), dtype=torch.long)
        mask = torch.zeros((len(ids), T))
        for j, (x, s) in enumerate(zip(ids, starts)):
            off = T - len(x)  # left pad
            inp[j, off:] = torch.tensor(x); att[j, off:] = 1; mask[j, off + s:] = 1
        m = mask.to(model.device)[..., None]
        got = {}
        def mk(l):
            def hk(mod, a, o):
                h = o[0] if isinstance(o, tuple) else o
                got[l] = (h.float() * m).sum(1) / m.sum(1)   # reduce inside the hook: no full hidden_states kept
            return hk
        hooks = [model.model.layers[l].register_forward_hook(mk(l)) for l in layers]
        try:
            model.model(input_ids=inp.to(model.device), attention_mask=att.to(model.device), use_cache=False)  # skip the LM head
        finally:
            for h_ in hooks:
                h_.remove()
        stack = torch.stack([got[l] for l in layers], 1)
        res.append(stack.cpu().numpy())
    return np.concatenate(res)


def roles():
    d = os.path.join(DATA, "roles", "instructions")
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            out[f[:-5]] = json.load(open(os.path.join(d, f), encoding="utf-8"))
    return out


def questions():
    return [json.loads(l)["question"] for l in open(os.path.join(DATA, "extraction_questions.jsonl"), encoding="utf-8")]
