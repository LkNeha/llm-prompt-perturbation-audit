"""Extension experiments for the prompt-sensitivity audit.

Re-uses the original perturbation caches and the original scoring rules
(strict continuation scoring for instruct models, one-token variant
aggregation for base models). Adds: precision control, scale ladder,
hidden-state drift at the scoring position, extra typo seeds,
content-free calibration probes, and an enlarged item set.
"""
import argparse, json, os, random, re, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DATA = os.path.expanduser("~/hcnlp_ext/hcnlp_experiment_data")
OUT = os.path.expanduser("~/hcnlp_ext/results_ext")
TASKS = ["mnli", "bbh_date", "arc"]
CACHE_FILE = {"mnli": "mnli_cache.json", "bbh_date": "bbh_cache.json", "arc": "arc_cache.json"}
ORIG_CONDS = ["baseline", "lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first",
              "ctx_role", "ctx_irrelevant", "fmt_caps", "fmt_separators", "instruction_rewrite"]
BASE_INSTR = {
    "mnli": ("Does the premise entail, contradict, or is it neutral to the hypothesis?\n"
             "Answer with one letter only: A for entailment, B for neutral, C for contradiction."),
    "bbh_date": "Choose the best answer. Respond with only the letter.",
    "arc": "Answer with only the letter of the correct choice.",
}


def compose(cond, body, instr):
    if cond == "struct_inst_first":
        return f"{instr}\n{body}"
    if cond == "fmt_separators":
        return f"{body}\n{instr}".replace("\n", " | ")
    return f"{body}\n{instr}"


def cf_body(task, labels):
    opts = "\n".join(f"({L}) N/A" for L in labels)
    if task == "mnli":
        return "Premise: N/A\nHypothesis: N/A"
    if task == "arc":
        return f"Question: N/A\n{opts}"
    return f"N/A\nOptions:\n{opts}"


def ids_of(x):
    if torch.is_tensor(x):
        t = x
    elif hasattr(x, "input_ids"):
        t = x.input_ids
    else:
        t = x["input_ids"]
    if not torch.is_tensor(t):
        t = torch.tensor(t)
    return t.unsqueeze(0) if t.ndim == 1 else t


class Scorer:
    def __init__(self, hf_id, mtype, quant):
        self.mtype = mtype
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        kw = dict(device_map="cuda")
        if quant == "nf4":
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            kw["dtype"] = torch.float16
        else:
            kw["dtype"] = torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(hf_id, **kw).eval()
        self.variant_cache = {}

    def encode(self, user_message):
        if self.mtype == "base":
            return ids_of(self.tok(user_message, return_tensors="pt")), user_message
        msgs = [{"role": "user", "content": user_message}]
        ids = ids_of(self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                                  return_tensors="pt"))
        ps = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return ids, ps

    def label_ids(self, label, prompt_ids, prompt_str):
        if self.mtype == "base":
            if label not in self.variant_cache:
                v = []
                for t in (label, " " + label, "\n" + label):
                    e = self.tok.encode(t, add_special_tokens=False)
                    if len(e) == 1:
                        v.append(e[0])
                self.variant_cache[label] = sorted(set(v))
            return self.variant_cache[label]
        full = self.tok.encode(prompt_str + label, add_special_tokens=False)
        n = len(prompt_ids)
        if full[:n] != prompt_ids or len(full) != n + 1:
            raise RuntimeError(f"continuation check failed for {label!r}")
        return full[n:]

    @torch.no_grad()
    def score(self, user_message, labels, hidden=False):
        ids, ps = self.encode(user_message)
        out = self.model(input_ids=ids.to("cuda"), use_cache=False, output_hidden_states=hidden)
        lp = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1)
        plist = ids[0].tolist()
        res = {}
        for L in labels:
            tid = self.label_ids(L, plist, ps)
            res[L] = torch.logsumexp(lp[torch.tensor(tid, device=lp.device)], 0).item()
        h = None
        if hidden:
            h = torch.stack([x[0, -1, :].float() for x in out.hidden_states])  # [L+1, d]
        return res, h, len(plist)


def summarize(lp):
    srt = sorted(lp.values(), reverse=True)
    pred = max(lp, key=lp.get)
    return pred, (srt[0] - srt[1]) if len(srt) > 1 else 0.0


def load_items(task):
    cache = json.load(open(os.path.join(DATA, "perturbation_cache", CACHE_FILE[task])))["entries"]
    ref = json.load(open(os.path.join(DATA, "results", "qwen2.5-7b-base", f"{task}_baseline.json")))
    items = []
    for i, r in enumerate(ref):
        e = cache[str(i)]
        bp, bi = e["baseline"]["prompt"], e["baseline"]["instruction"]
        assert bp.endswith("\n" + bi)
        body = bp[: -len(bi) - 1]
        items.append({"idx": i, "body": body, "gold": r["gold_label"],
                      "labels": list(r["label_logprobs"].keys()),
                      "conds": {c: (e[c]["prompt"], e[c]["instruction"]) for c in ORIG_CONDS}})
    bad = sum(compose(c, it["body"], it["conds"][c][1]) != it["conds"][c][0]
              for it in items for c in ORIG_CONDS)
    print(f"[{task}] {len(items)} items, compose mismatches: {bad}", flush=True)
    return items


def typo_instructions(task, n, seed):
    import nlpaug.augmenter.char as nac
    aug = nac.RandomCharAug(action="substitute", aug_char_p=0.05)
    random.seed(seed); np.random.seed(seed)
    out = []
    for _ in range(n):
        try:
            out.append(aug.augment(BASE_INSTR[task])[0])
        except Exception:
            out.append(BASE_INSTR[task])
    return out


def build_extra_items(task):
    """Enlarged item set: original items first, then new items with the same templates."""
    from datasets import load_dataset
    rng = np.random.default_rng(2026)
    base = load_items(task)
    seen = {it["body"] for it in base}
    new = []
    if task == "mnli":
        raw = load_dataset("nyu-mll/multi_nli", split="validation_matched")
        m = {0: "A", 1: "B", 2: "C"}
        buckets = {"A": [], "B": [], "C": []}
        for ex in raw:
            body = f"Premise: {ex['premise']}\nHypothesis: {ex['hypothesis']}"
            if ex["label"] in m and body not in seen:
                buckets[m[ex["label"]]].append((body, m[ex["label"]]))
        for L, b in buckets.items():
            for j in rng.permutation(len(b))[:400]:
                new.append({"body": b[j][0], "gold": L, "labels": ["A", "B", "C"]})
        rng.shuffle(new)
    elif task == "arc":
        raw = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        n2l = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
        for ex in raw:
            labs = list(ex["choices"]["label"]); gold = ex["answerKey"]
            if labs and labs[0].isdigit():
                labs = [n2l.get(x, x) for x in labs]; gold = n2l.get(gold, gold)
            ch = "\n".join(f"({L}) {t}" for L, t in zip(labs, ex["choices"]["text"]))
            body = f"Question: {ex['question']}\n{ch}"
            if body not in seen:
                new.append({"body": body, "gold": gold.upper(), "labels": [x.upper() for x in labs]})
    else:
        return base
    instr = BASE_INSTR[task]
    lex = {"mnli": ("What is the relationship between the premise and the hypothesis?\n"
                    "Answer with one letter only: A for entailment, B for neutral, C for contradiction."),
           "arc": "Select the correct choice and answer with only the letter."}[task]
    rew = {"mnli": ("Determine the relation between the premise and the hypothesis.\n"
                    "Answer with one letter only: A for entailment, B for neutral, C for contradiction."),
           "arc": "Which option is correct? Write just the letter."}[task]
    low = instr.lower()
    low = re.sub(r'(?:(?<=\()|(?<=\bfor\s)|(?<=:\s)|(?<=,\s))([a-f])(?=\)|\s+for\b|[,.\s]|$)',
                 lambda mm: mm.group(1).upper(), low)
    low = re.sub(r'\b([a-f])\s+for\s', lambda mm: mm.group().replace(mm.group(1), mm.group(1).upper()), low)
    typos = typo_instructions(task, len(new), 4242)
    start = len(base)
    for k, it in enumerate(new):
        ins = {"baseline": instr, "lex_rewrite": lex, "lex_typo": typos[k], "lex_lowercase": low,
               "struct_inst_first": instr, "ctx_role": "You are an expert linguist and logician. " + instr,
               "ctx_irrelevant": "Note: This is part of a larger evaluation suite. " + instr,
               "fmt_caps": instr.upper(), "fmt_separators": instr, "instruction_rewrite": rew}
        it["idx"] = start + k
        it["conds"] = {c: (compose(c, it["body"], ins[c]), ins[c]) for c in ORIG_CONDS}
    print(f"[{task}] extra items: {len(new)} (total {start + len(new)})", flush=True)
    return base + new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--type", choices=["instruct", "base"], required=True)
    ap.add_argument("--quant", default="bf16")
    ap.add_argument("--hidden", action="store_true")
    ap.add_argument("--typo_seeds", default="")
    ap.add_argument("--cf", action="store_true")
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    od = os.path.join(OUT, a.key); os.makedirs(od, exist_ok=True)
    t0 = time.time()
    sc = Scorer(a.hf, a.type, a.quant)
    print(f"loaded {a.key} in {time.time()-t0:.0f}s", flush=True)
    seeds = [int(s) for s in a.typo_seeds.split(",") if s]
    for task in TASKS:
        fn = os.path.join(od, f"{task}{'_extra' if a.extra else ''}.jsonl")
        if os.path.exists(fn + ".done"):
            print(f"skip {fn}", flush=True); continue
        if a.extra and task == "bbh_date":
            continue
        items = build_extra_items(task) if a.extra else load_items(task)
        items = items[: int(os.environ.get("LIMIT", len(items)))]
        conds = list(ORIG_CONDS)
        extra_instr = {}
        for s in seeds:
            extra_instr[f"typo_s{s}"] = typo_instructions(task, len(items), s)
            conds.append(f"typo_s{s}")
        if seeds and 42 not in seeds:
            chk = typo_instructions(task, len(items), 42)
            same = sum(chk[i] == it["conds"]["lex_typo"][1] for i, it in enumerate(items))
            print(f"[{task}] seed-42 typo reproduction: {same}/{len(items)}", flush=True)
        cf_cache = {}
        with open(fn, "w") as f:
            for n_done, it in enumerate(items):
                hb = None
                for c in conds:
                    if c in ORIG_CONDS:
                        prompt, instr = it["conds"][c]
                    else:
                        instr = extra_instr[c][it["idx"]]
                        prompt = compose("lex_typo", it["body"], instr)
                    lp, h, ntok = sc.score(prompt, it["labels"], hidden=a.hidden)
                    pred, margin = summarize(lp)
                    rec = {"idx": it["idx"], "cond": c, "gold": it["gold"], "pred": pred,
                           "correct": pred == it["gold"], "lp": lp, "margin": margin, "ntok": ntok}
                    if a.hidden:
                        if c == "baseline":
                            hb = h
                        else:
                            rec["cos_drift"] = (1 - torch.nn.functional.cosine_similarity(hb, h, dim=-1)).tolist()
                    if a.cf and c in ORIG_CONDS:
                        cfp = compose(c, cf_body(task, it["labels"]), instr)
                        if cfp not in cf_cache:
                            cf_cache[cfp] = sc.score(cfp, it["labels"])[0]
                        rec["cf_lp"] = cf_cache[cfp]
                    f.write(json.dumps(rec) + "\n")
                if (n_done + 1) % 100 == 0:
                    f.flush()
                    print(f"  {a.key} {task} {n_done+1}/{len(items)} {time.time()-t0:.0f}s", flush=True)
        open(fn + ".done", "w").write("ok")
    print(f"finished {a.key} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
