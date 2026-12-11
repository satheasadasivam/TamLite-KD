#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TamLite-KD: Lightweight and Obfuscation-Robust Code-Mixed Tamil-English
Cyberbullying Detection via Clean-to-Noisy Knowledge Distillation.

One script runs the whole study and writes every table/figure for the paper:
  1. Data   : DravidianLangTech Tamil-English offensive-language corpus (YouTube comments)
  2. Attacks: 8 obfuscation attacks (leet, homoglyph, repeat, space, punct, vowel-drop,
              emoji, transliteration-variant) at 3 intensities
  3. Baselines: TF-IDF+LR, Char-SVM, Word-BiLSTM, mBERT
  4. Teachers : MuRIL and XLM-R (fine-tuned) + their ensemble
  5. Student  : TamLite (char-CNN + BiGRU + attention + hashed word-bag, ~2.5M params)
               trained with clean-to-noisy KD + consistency regularisation
  6. Ablations, multi-seed mean/std, paired bootstrap significance,
     CPU latency, model size, INT8 dynamic quantisation.

Resumable: every finished component is cached in --out; rerunning skips it.

Usage
  python tamlite_kd.py --smoke --out smoke_results      # 2-4 min sanity check (CPU ok)
  python tamlite_kd.py --out results                     # full study (GPU recommended)
  python tamlite_kd.py --data_dir mydata --out results   # own CSVs: train.csv/val.csv/test.csv (text,label)
"""
import argparse, json, os, sys, time, math, random, re, unicodedata, platform, copy, zlib, warnings, io

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
OUT = "results"


# ----------------------------------------------------------------------------- utils
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


# ----------------------------------------------------------------------------- text
URL = re.compile(r"https?://\S+|www\.\S+")
MENT = re.compile(r"@\w+")


def normalise(t):
    """Input normalisation applied identically to every model (before and after attack)."""
    t = unicodedata.normalize("NFC", str(t)).lower()
    t = URL.sub(" <url> ", t)
    t = MENT.sub(" <user> ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)          # cap character runs at 2
    return re.sub(r"\s+", " ", t).strip()


# ----------------------------------------------------------------------------- attacks
LEET = {'a': ['@', '4'], 'e': ['3'], 'i': ['1', '!'], 'o': ['0'], 's': ['$', '5'],
        't': ['7'], 'l': ['1'], 'g': ['9'], 'b': ['8']}
HOMO = {'a': 'а', 'e': 'е', 'o': 'о', 'p': 'р', 'c': 'с', 'x': 'х', 'y': 'у', 'i': 'і', 'k': 'к'}  # Cyrillic
EMOJI = ['😂', '🤣', '😡', '🔥', '💩', '👎', '😏', '🙄']
TRANSLIT = [('aa', 'a'), ('a', 'aa'), ('ee', 'i'), ('i', 'ee'), ('oo', 'u'), ('u', 'oo'),
            ('th', 't'), ('t', 'th'), ('zh', 'l'), ('l', 'zh'), ('dh', 'd'), ('d', 'dh'),
            ('v', 'w'), ('w', 'v'), ('k', 'g'), ('sh', 's')]
ATTACKS = ['leet', 'homoglyph', 'repeat', 'space', 'punct', 'vowel_drop', 'emoji', 'translit']
LEVELS = {'low': 0.15, 'med': 0.30, 'high': 0.50}
VOWELS = set('aeiou')
# Attacks NEVER used for training augmentation (held-out generalisation test)
UNSEEN = ['merge', 'typo', 'zwsp', 'swap']
ZW = ['​', '‌', '‍']
_rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
KEYB = {}
for _r, _row in enumerate(_rows):
    for _c, _ch in enumerate(_row):
        nb = []
        for dr in (-1, 0, 1):
            rr = _r + dr
            if 0 <= rr < 3:
                for dc in (-1, 0, 1):
                    cc = _c + dc
                    if (dr or dc) and 0 <= cc < len(_rows[rr]):
                        nb.append(_rows[rr][cc])
        KEYB[_ch] = nb


class Obfuscator:
    """Word-level adversarial obfuscation of code-mixed (romanised) text."""

    def __init__(self, seed, p=0.30, attacks=None):
        self.rng = random.Random(seed)
        self.p = p
        self.attacks = attacks or ATTACKS

    def word(self, w, a):
        r = self.rng
        if len(w) < 3 or w.startswith('<'):
            return w
        if a == 'leet':
            idx = [i for i, c in enumerate(w) if c in LEET]
            if not idx:
                return w
            ch = list(w)
            for i in r.sample(idx, max(1, len(idx) // 2)):
                ch[i] = r.choice(LEET[ch[i]])
            return ''.join(ch)
        if a == 'homoglyph':
            idx = [i for i, c in enumerate(w) if c in HOMO]
            if not idx:
                return w
            ch = list(w)
            for i in r.sample(idx, max(1, len(idx) // 2)):
                ch[i] = HOMO[ch[i]]
            return ''.join(ch)
        if a == 'repeat':
            i = r.randrange(len(w))
            return w[:i + 1] + w[i] + w[i + 1:]
        if a == 'space':
            return ' '.join(w)
        if a == 'punct':
            return r.choice('.*-_').join(w)
        if a == 'vowel_drop':
            v = w[0] + ''.join(c for c in w[1:] if c not in VOWELS)
            return v if len(v) >= 2 and v != w else w
        if a == 'emoji':
            return w + r.choice(EMOJI)
        if a == 'translit':
            cands = [(s, t) for s, t in TRANSLIT if s in w]
            if not cands:
                return w
            s, t = r.choice(cands)
            return w.replace(s, t, 1)
        if a == 'typo':
            idx = [i for i, c in enumerate(w) if c in KEYB]
            if not idx:
                return w
            i = r.choice(idx)
            return w[:i] + r.choice(KEYB[w[i]]) + w[i + 1:]
        if a == 'zwsp':
            i = r.randrange(1, len(w))
            return w[:i] + r.choice(ZW) + w[i:]
        if a == 'swap':
            if len(w) < 4:
                return w
            i = r.randrange(1, len(w) - 2)
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        return w

    def __call__(self, text, attack=None):
        words = text.split()
        out, changed, i = [], False, 0
        while i < len(words):
            w = words[i]
            if self.rng.random() < self.p:
                a = attack or self.rng.choice(self.attacks)
                if a == 'merge':
                    if i + 1 < len(words):
                        out.append(w + words[i + 1]); changed = True; i += 2
                        continue
                else:
                    nw = self.word(w, a)
                    changed |= nw != w
                    w = nw
            out.append(w)
            i += 1
        if not changed and words:                      # guarantee >=1 perturbation
            a = attack or self.rng.choice(self.attacks)
            if a == 'merge' and len(words) > 1:
                j = self.rng.randrange(len(words) - 1)
                out = words[:j] + [words[j] + words[j + 1]] + words[j + 2:]
            else:
                order = list(range(len(words)))
                self.rng.shuffle(order)
                for j in order:
                    nw = self.word(words[j], a)
                    if nw != words[j]:
                        out = list(words); out[j] = nw
                        break
        return normalise(' '.join(out))


# ----------------------------------------------------------------------------- data
def synthetic_data(n=1200, seed=0):
    """Tiny synthetic Tanglish corpus, ONLY for --smoke pipeline testing (never for the paper)."""
    r = random.Random(seed)
    pos = ["padam semma mass", "thalaivar vera level", "music super ah iruku", "trailer verithanam",
           "bgm goosebumps", "waiting for this movie", "anirudh rocks", "intha song romba pidikum",
           "first day first show", "family audience ku nalla padam", "climax sema", "nice acting bro"]
    ind = ["nee oru loosu", "dei muttal payale", "un moonji ah paaru", "waste fellow nee",
           "poda kena", "unaku arivu illa da", "comedy piece nee", "loosu mathiri pesatha"]
    grp = ["intha fans ellam waste", "antha ooru kaaranga ellam fraud", "ivanga gang ellam loosu",
           "intha group ae mokka"]
    oth = ["director oru fraud", "producer waste panitaru", "channel ae fake", "intha show worst"]
    unt = ["mokka padam", "worst trailer ever", "kevalama iruku", "chee enna padam ithu"]
    fill = ["da", "bro", "ji", "machi", "", "", "!!", "😂", "anna", "🔥"]
    pools = [("Not_offensive", pos), ("Offensive_Untargetede", unt),
             ("Offensive_Targeted_Insult_Individual", ind),
             ("Offensive_Targeted_Insult_Group", grp), ("Offensive_Targeted_Insult_Other", oth)]
    weights = [0.6, 0.1, 0.12, 0.09, 0.09]
    rows = []
    for _ in range(n):
        lab, pool = r.choices(pools, weights)[0]
        t = r.choice(pool) + " " + r.choice(fill)
        if r.random() < 0.3:
            t = r.choice(fill) + " " + t + " " + r.choice(pos if lab != "Not_offensive" else ind[:2] if r.random() < .1 else pos)
        rows.append((t, lab))
    return pd.DataFrame(rows, columns=["text", "label"])


def load_raw(args):
    info = {}
    if args.smoke:
        df = synthetic_data(1200, args.base_seed)
        tr, te = train_test_split(df, test_size=0.2, random_state=0, stratify=df.label)
        tr, va = train_test_split(tr, test_size=0.125, random_state=0, stratify=tr.label)
        info["source"] = "SYNTHETIC smoke-test data (not for reporting)"
        return tr, va, te, info
    if args.data_dir:
        tr = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
        va = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
        te = pd.read_csv(os.path.join(args.data_dir, "test.csv"))
        info["source"] = f"local CSVs: {args.data_dir}"
        return tr[["text", "label"]], va[["text", "label"]], te[["text", "label"]], info
    from datasets import load_dataset
    ds, err = None, None
    for name in ["community-datasets/offenseval_dravidian", "offenseval_dravidian"]:
        try:
            ds = load_dataset(name, "tamil")
            info["source"] = f"HuggingFace {name} (tamil)"
            break
        except Exception as e:  # noqa
            err = e
    if ds is None:
        raise RuntimeError(f"Could not download dataset ({err}). Download the DravidianLangTech-2021 "
                           f"Tamil offensive data and pass --data_dir with train/val/test.csv.")
    names = ds["train"].features["label"].names

    def todf(split):
        d = ds[split].to_pandas()
        d = d[d["label"] >= 0]
        d["label"] = d["label"].map(lambda i: names[i])
        return d[["text", "label"]]
    tr = todf("train")
    if "test" in ds and len(todf("test")) > 0:
        te = todf("test")
        va = todf("validation")
        info["split_note"] = "official train / validation / test"
    else:
        te = todf("validation")
        tr, va = train_test_split(tr, test_size=0.1, random_state=13, stratify=tr.label)
        info["split_note"] = ("official validation used as TEST; 10% stratified hold-out of "
                              "official train used as VALIDATION (seed 13)")
    return tr, va, te, info


def prepare_data(args):
    path = os.path.join(OUT, "data_cache.pkl")
    if os.path.exists(path) and not args.force:
        return pd.read_pickle(path)
    tr, va, te, info = load_raw(args)
    drop = {"not-tamil", "not_tamil", "nottamil"}
    out = {}
    for nm, d in [("train", tr), ("val", va), ("test", te)]:
        d = d.copy()
        d = d[~d.label.astype(str).str.lower().isin(drop)]
        d["text"] = d.text.astype(str).map(normalise)
        d = d[d.text.str.len() > 0].reset_index(drop=True)
        out[nm] = d
    labels_all = sorted(out["train"].label.unique(), key=lambda s: (s != "Not_offensive", s))
    if args.task == "binary":
        names = ["Not_offensive", "Offensive"]
        mp = {l: (0 if l == "Not_offensive" else 1) for l in labels_all}
    else:
        names = labels_all
        mp = {l: i for i, l in enumerate(names)}
    for nm in out:
        out[nm]["fine_label"] = out[nm].label
        out[nm]["y"] = out[nm].label.map(mp)
        out[nm] = out[nm].dropna(subset=["y"]).reset_index(drop=True)
        out[nm]["y"] = out[nm].y.astype(int)
    # fixed obfuscated copies ------------------------------------------------
    ob_tr = Obfuscator(seed=args.base_seed + 7, p=LEVELS["med"])
    out["train"]["noisy"] = [ob_tr(t) for t in out["train"].text]
    tests = {"clean": out["test"].text.tolist()}
    for i, (lv, p) in enumerate(LEVELS.items()):
        ob = Obfuscator(seed=1000 + i, p=p)
        tests[f"obf_{lv}"] = [ob(t) for t in out["test"].text]
    for j, a in enumerate(ATTACKS):
        ob = Obfuscator(seed=2000 + j, p=LEVELS["med"], attacks=[a])
        tests[f"atk_{a}"] = [ob(t, attack=a) for t in out["test"].text]
    for j, a in enumerate(UNSEEN):
        ob = Obfuscator(seed=4000 + j, p=LEVELS["med"], attacks=[a])
        tests[f"uns_{a}"] = [ob(t, attack=a) for t in out["test"].text]
    for lv in ["med", "high"]:
        ob = Obfuscator(seed=5000 + (lv == "high"), p=LEVELS[lv], attacks=UNSEEN)
        tests[f"unsmix_{lv}"] = [ob(t) for t in out["test"].text]
    ob_va = Obfuscator(seed=3000, p=LEVELS["med"])
    out["val_noisy"] = [ob_va(t) for t in out["val"].text]
    out["tests"] = tests
    out["names"] = names
    # stats -----------------------------------------------------------------
    stats = {"info": info, "task": args.task, "label_names": names}
    for nm in ["train", "val", "test"]:
        d = out[nm]
        stats[nm] = {"n": len(d), "fine_label_counts": d.fine_label.value_counts().to_dict(),
                     "y_counts": {names[k]: int(v) for k, v in d.y.value_counts().sort_index().items()},
                     "avg_words": float(d.text.str.split().map(len).mean()),
                     "avg_chars": float(d.text.str.len().mean()),
                     "pct_tamil_script": float(d.text.map(lambda s: bool(re.search('[஀-௿]', s))).mean() * 100)}
    jdump(stats, os.path.join(OUT, "data_stats.json"))
    ex = pd.DataFrame({k: v[:50] for k, v in tests.items()})
    ex.to_csv(os.path.join(OUT, "attack_examples.csv"), index=False, encoding="utf-8-sig")
    pd.to_pickle(out, path)
    return out


# ----------------------------------------------------------------------------- metrics
def metrics(y, pred, names):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"acc": accuracy_score(y, pred), "macro_p": p, "macro_r": r, "macro_f1": f,
            "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0)}


def eval_all(pred_fn, tests, y, names):
    """pred_fn(list[str]) -> logits or labels. Returns per-condition metrics + raw preds."""
    res, preds = {}, {}
    for cond, texts in tests.items():
        out = pred_fn(texts)
        pr = out.argmax(1) if out.ndim == 2 else out
        preds[cond] = pr.tolist()
        res[cond] = metrics(y, pr, names)
    return res, preds


def class_weights(y, n):
    cnt = np.bincount(y, minlength=n).astype(float)
    w = np.sqrt(cnt.sum() / (n * np.maximum(cnt, 1)))
    return torch.tensor(w / w.mean(), dtype=torch.float)


def cpu_latency(fn, texts, n):
    """Mean / p95 single-sample latency (ms) on 1 CPU thread."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    texts = texts[:n]
    for t in texts[:5]:
        fn([t])
    ts = []
    for t in texts:
        s = time.perf_counter(); fn([t]); ts.append((time.perf_counter() - s) * 1000)
    torch.set_num_threads(old)
    return float(np.mean(ts)), float(np.percentile(ts, 95))


def size_mb(state_dict):
    buf = io.BytesIO(); torch.save(state_dict, buf)
    return buf.getbuffer().nbytes / 1e6


# ----------------------------------------------------------------------------- classical baselines
def run_classical(D, args):
    path = os.path.join(OUT, "baselines_classical.json")
    if os.path.exists(path) and not args.force:
        return jload(path)
    tr, names, y_te = D["train"], D["names"], D["test"].y.values
    cfgs = {
        "TF-IDF+LR": (TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)),
        "Char-TF-IDF+SVM": (TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                            LinearSVC(class_weight="balanced", C=0.5)),
    }
    # same classical models trained on clean + obfuscated training data (fair robustness baseline)
    cfgs["TF-IDF+LR+AUG"] = (TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0))
    cfgs["Char-TF-IDF+SVM+AUG"] = (TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                                   LinearSVC(class_weight="balanced", C=0.5))
    res = {}
    for nm, (vec, clf) in cfgs.items():
        t0 = time.time()
        if nm.endswith("+AUG"):
            X = vec.fit_transform(pd.concat([tr.text, tr.noisy]))
            clf.fit(X, np.concatenate([tr.y.values, tr.y.values]))
        else:
            X = vec.fit_transform(tr.text)
            clf.fit(X, tr.y)
        fn = lambda texts, vec=vec, clf=clf: clf.predict(vec.transform(texts))
        m, preds = eval_all(fn, D["tests"], y_te, names)
        lat = cpu_latency(fn, D["tests"]["clean"], args.lat_n)
        n_par = X.shape[1] * (len(names) if len(names) > 2 else 1)
        res[nm] = {"metrics": m, "preds": preds, "params_M": n_par / 1e6,
                   "size_MB": n_par * 4 / 1e6, "lat_ms": lat[0], "lat_p95": lat[1],
                   "train_s": time.time() - t0}
        log(f"{nm}: clean F1={m['clean']['macro_f1']:.4f} obf_med={m['obf_med']['macro_f1']:.4f}")
    jdump(res, path)
    return res


# ----------------------------------------------------------------------------- transformers
def build_tiny_local(name, train_texts, n_labels):
    """Small randomly-initialised BERT + WordPiece trained on the data (smoke test only)."""
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers
    from transformers import PreTrainedTokenizerFast, BertConfig, BertForSequenceClassification
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.train_from_iterator(train_texts, trainers.WordPieceTrainer(
        vocab_size=2000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    from tokenizers.processors import TemplateProcessing
    tk.post_processor = TemplateProcessing(single="[CLS] $A [SEP]",
                                           special_tokens=[("[CLS]", tk.token_to_id("[CLS]")),
                                                           ("[SEP]", tk.token_to_id("[SEP]"))])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                  cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    h = 64 if name.endswith("a") else 96
    cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=h, num_hidden_layers=2,
                     num_attention_heads=4, intermediate_size=h * 2, num_labels=n_labels,
                     max_position_embeddings=256, pad_token_id=tok.pad_token_id)
    return tok, BertForSequenceClassification(cfg)


def load_hf(name, D, n_labels):
    if name.startswith("tiny-local"):
        return build_tiny_local(name, D["train"].text.tolist() + D["train"].noisy.tolist(), n_labels)
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=n_labels)
    return tok, model


def hf_batches(tok, texts, max_len, bs, device):
    enc = tok(list(texts), truncation=True, max_length=max_len)
    ids = enc["input_ids"]
    order = np.argsort([len(x) for x in ids])
    pad = tok.pad_token_id
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        L = max(len(ids[i]) for i in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        for k, i in enumerate(idx):
            x[k, :len(ids[i])] = torch.tensor(ids[i])
        yield idx, x.to(device), (x != pad).long().to(device)


@torch.no_grad()
def hf_predict(model, tok, texts, args, device, bs=None):
    model.eval()
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    for idx, x, m in hf_batches(tok, texts, args.max_len, bs or args.batch * 2, device):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            lo = model(input_ids=x, attention_mask=m).logits
        out[idx] = lo.float().cpu().numpy()
    return out


def train_hf(name, D, args, seed, device, role):
    d = os.path.join(OUT, "transformers", f"{safe(name)}_s{seed}")
    if os.path.exists(os.path.join(d, "result.json")) and not args.force:
        log(f"[cache] {name} seed {seed}")
        r = jload(os.path.join(d, "result.json"))
        r["logits"] = dict(np.load(os.path.join(d, "logits.npz")))
        return r
    os.makedirs(d, exist_ok=True)
    set_seed(seed)
    names = D["names"]; n = len(names)
    tok, model = load_hf(name, D, n)
    model.to(device)
    tr = D["train"]
    enc = tok(tr.text.tolist(), truncation=True, max_length=args.max_len)["input_ids"]
    y = torch.tensor(tr.y.values)
    cw = class_weights(tr.y.values, n).to(device)
    lr = args.lr_tf if not name.startswith("tiny-local") else 1e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = math.ceil(len(enc) / args.batch) * args.tf_epochs
    warm = int(0.1 * steps)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, warm), max(0.0, (steps - s) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    pad = tok.pad_token_id
    best, best_state, hist = -1, None, []
    t0 = time.time()
    for ep in range(args.tf_epochs):
        model.train()
        perm = np.random.permutation(len(enc))
        tot = 0
        for s in range(0, len(perm), args.batch):
            idx = perm[s:s + args.batch]
            L = max(len(enc[i]) for i in idx)
            x = torch.full((len(idx), L), pad, dtype=torch.long)
            for k, i in enumerate(idx):
                x[k, :len(enc[i])] = torch.tensor(enc[i])
            x = x.to(device); m = (x != pad).long()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                lo = model(input_ids=x, attention_mask=m).logits
            loss = F.cross_entropy(lo.float(), y[idx].to(device), weight=cw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item() * len(idx)
        vl = hf_predict(model, tok, D["val"].text.tolist(), args, device)
        vf = f1_score(D["val"].y, vl.argmax(1), average="macro")
        hist.append({"epoch": ep + 1, "train_loss": tot / len(enc), "val_macro_f1": vf})
        log(f"{name} s{seed} ep{ep + 1}: loss={tot / len(enc):.4f} val F1={vf:.4f}")
        if vf > best:
            best = vf
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_s = time.time() - t0
    model.load_state_dict(best_state); del best_state
    y_te = D["test"].y.values
    logits = {"val": hf_predict(model, tok, D["val"].text.tolist(), args, device)}
    m, preds = {}, {}
    for c, texts in D["tests"].items():
        lo = hf_predict(model, tok, texts, args, device)
        logits[f"test_{c}"] = lo
        preds[c] = lo.argmax(1).tolist()
        m[c] = metrics(y_te, lo.argmax(1), names)
    if role == "teacher":
        logits["train_clean"] = hf_predict(model, tok, tr.text.tolist(), args, device)
        logits["train_noisy"] = hf_predict(model, tok, tr.noisy.tolist(), args, device)
    n_par = sum(p.numel() for p in model.parameters())
    sz = size_mb(model.state_dict())
    model.cpu()
    lat = cpu_latency(lambda t: hf_predict(model, tok, t, args, torch.device("cpu"), bs=1),
                      D["tests"]["clean"], max(10, args.lat_n // 4))
    r = {"name": name, "seed": seed, "role": role, "metrics": m, "preds": preds, "history": hist,
         "best_val_f1": best, "params_M": n_par / 1e6, "size_MB": sz, "lat_ms": lat[0],
         "lat_p95": lat[1], "train_s": train_s}
    jdump(r, os.path.join(d, "result.json"))
    np.savez_compressed(os.path.join(d, "logits.npz"), **logits)
    log(f"{name} s{seed}: TEST clean F1={m['clean']['macro_f1']:.4f} obf_med={m['obf_med']['macro_f1']:.4f}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    r["logits"] = logits
    return r


# ----------------------------------------------------------------------------- small models
class CharVocab:
    def __init__(self, texts, min_freq=2):
        from collections import Counter
        c = Counter(ch for t in texts for ch in t)
        self.itos = ["<pad>", "<unk>"] + sorted(ch for ch, k in c.items() if k >= min_freq)
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)


def word_hashes(text, buckets, max_words):
    w = text.split()
    feats = w + [a + "_" + b for a, b in zip(w, w[1:])]
    return [zlib.crc32(f.encode("utf-8")) % (buckets - 1) + 1 for f in feats[:max_words]]


class TamLiteEncoder:
    def __init__(self, vocab, buckets, max_chars, max_words):
        self.v, self.b, self.mc, self.mw = vocab, buckets, max_chars, max_words

    def __call__(self, texts):
        L = max(1, min(self.mc, max(len(t) for t in texts)))
        L += L % 2
        c = torch.zeros((len(texts), L), dtype=torch.long)
        W = [word_hashes(t, self.b, self.mw) for t in texts]
        w = torch.zeros((len(texts), max(1, max(len(x) for x in W))), dtype=torch.long)
        for i, t in enumerate(texts):
            ids = [self.v.stoi.get(ch, 1) for ch in t[:L]]
            if ids:
                c[i, :len(ids)] = torch.tensor(ids)
            if W[i]:
                w[i, :len(W[i])] = torch.tensor(W[i])
        return {"chars": c, "words": w}


class TamLite(nn.Module):
    """Char multi-kernel CNN -> BiGRU -> additive attention, fused with hashed word/bigram bag."""

    def __init__(self, n_chars, n_classes, buckets=2 ** 15, cdim=48, wdim=64, conv=128, hid=96, drop=0.3):
        super().__init__()
        self.cemb = nn.Embedding(n_chars, cdim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(cdim, conv, k, padding=k // 2) for k in (3, 5, 7)])
        self.gru = nn.GRU(3 * conv, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1)
        self.wemb = nn.EmbeddingBag(buckets, wdim, mode="mean", padding_idx=0)
        self.fc1 = nn.Linear(2 * hid + wdim, 128)
        self.fc2 = nn.Linear(128, n_classes)
        self.drop = nn.Dropout(drop)

    def forward(self, chars, words):
        mask = (chars != 0).float()
        x = self.cemb(chars).transpose(1, 2)
        L = x.size(2)
        x = torch.cat([F.relu(c(x))[:, :, :L] for c in self.convs], 1)
        x = F.max_pool1d(x, 2).transpose(1, 2)
        m = F.max_pool1d(mask.unsqueeze(1), 2).squeeze(1) > 0
        h, _ = self.gru(x)
        a = self.att(h).squeeze(-1).masked_fill(~m, -1e4)
        a = torch.softmax(a, -1)
        ctx = (h * a.unsqueeze(-1)).sum(1)
        w = self.wemb(words)
        z = self.drop(torch.cat([ctx, w], 1))
        return self.fc2(self.drop(F.relu(self.fc1(z))))


class WordEncoder:
    def __init__(self, texts, max_words=64, max_vocab=30000):
        from collections import Counter
        c = Counter(w for t in texts for w in t.split())
        self.itos = ["<pad>", "<unk>"] + [w for w, k in c.most_common(max_vocab) if k >= 2]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.mw = max_words

    def __call__(self, texts):
        ids = [[self.stoi.get(w, 1) for w in t.split()[:self.mw]] or [1] for t in texts]
        x = torch.zeros((len(texts), max(len(i) for i in ids)), dtype=torch.long)
        for k, i in enumerate(ids):
            x[k, :len(i)] = torch.tensor(i)
        return {"wids": x}


class WordBiLSTM(nn.Module):
    def __init__(self, n_vocab, n_classes, emb=128, hid=128, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * hid, n_classes)
        self.drop = nn.Dropout(drop)

    def forward(self, wids):
        h, _ = self.lstm(self.drop(self.emb(wids)))
        h = h.masked_fill((wids == 0).unsqueeze(-1), -1e4)
        return self.fc(self.drop(h.max(1).values))


@torch.no_grad()
def small_predict(model, enc, texts, device, bs=256):
    model.eval()
    outs = []
    for s in range(0, len(texts), bs):
        b = {k: v.to(device) for k, v in enc(texts[s:s + bs]).items()}
        outs.append(model(**b).float().cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0, 2))


VARIANTS = {
    # name                 aug    kd     kd target   consistency
    "S0_CE":            dict(aug=False, kd=False, kd_src=None,    cons=False),
    "S1_KD":            dict(aug=False, kd=True,  kd_src="clean", cons=False),
    "S2_AUG":           dict(aug=True,  kd=False, kd_src=None,    cons=False),
    "S3_KD+AUG(noisyT)": dict(aug=True, kd=True,  kd_src="noisy", cons=False),
    "S4_KD+AUG(cleanT)": dict(aug=True, kd=True,  kd_src="clean", cons=False),
    "TamLite-KD":       dict(aug=True,  kd=True,  kd_src="clean", cons=True),    # proposed
}


def kd_loss(s_logits, t_logits, T):
    return F.kl_div(F.log_softmax(s_logits / T, -1), F.softmax(t_logits / T, -1),
                    reduction="batchmean") * T * T


def train_small(kind, variant, D, args, seed, device, teacher=None, tag=None):
    tag = tag or variant
    d = os.path.join(OUT, "small", f"{safe(tag)}_s{seed}")
    if os.path.exists(os.path.join(d, "result.json")) and not args.force:
        log(f"[cache] {tag} seed {seed}")
        return jload(os.path.join(d, "result.json"))
    os.makedirs(d, exist_ok=True)
    set_seed(seed)
    cfg = VARIANTS[variant]
    tr, names = D["train"], D["names"]
    n = len(names)
    clean, noisy, y = tr.text.tolist(), tr.noisy.tolist(), tr.y.values
    vocab_texts = clean + (noisy if cfg["aug"] else [])
    if kind == "tamlite":
        enc = TamLiteEncoder(CharVocab(vocab_texts), args.buckets, args.max_chars, args.max_words)
        model = TamLite(len(enc.v), n, buckets=args.buckets)
    else:
        enc = WordEncoder(vocab_texts)
        model = WordBiLSTM(len(enc.itos), n)
    model.to(device)
    cw = class_weights(y, n).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_small, weight_decay=1e-4)
    tc = torch.tensor(teacher["train_clean"]) if cfg["kd"] else None
    tn = torch.tensor(teacher["train_noisy"]) if cfg["kd"] else None
    A, T, lam = args.kd_alpha, args.kd_T, args.cons_lambda
    best, best_state, bad, hist = -1, None, 0, []
    t0 = time.time()
    for ep in range(args.small_epochs):
        model.train()
        perm = np.random.permutation(len(clean))
        tot = 0
        for s in range(0, len(perm), args.batch_small):
            idx = perm[s:s + args.batch_small]
            yb = torch.tensor(y[idx]).to(device)
            bc = {k: v.to(device) for k, v in enc([clean[i] for i in idx]).items()}
            lc = model(**bc)
            ce_c = F.cross_entropy(lc, yb, weight=cw)
            loss_c = (1 - A) * ce_c + A * kd_loss(lc, tc[idx].to(device), T) if cfg["kd"] else ce_c
            loss = loss_c
            if cfg["aug"]:
                bn = {k: v.to(device) for k, v in enc([noisy[i] for i in idx]).items()}
                ln = model(**bn)
                ce_n = F.cross_entropy(ln, yb, weight=cw)
                if cfg["kd"]:
                    tgt = (tn if cfg["kd_src"] == "noisy" else tc)[idx].to(device)
                    loss_n = (1 - A) * ce_n + A * kd_loss(ln, tgt, T)
                else:
                    loss_n = ce_n
                loss = 0.5 * (loss_c + loss_n)
                if cfg["cons"]:
                    loss = loss + lam * F.kl_div(F.log_softmax(ln, -1), F.softmax(lc.detach(), -1),
                                                 reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx)
        vf = f1_score(D["val"].y, small_predict(model, enc, D["val"].text.tolist(), device).argmax(1), average="macro")
        hist.append({"epoch": ep + 1, "train_loss": tot / len(clean), "val_macro_f1": vf})
        if vf > best:
            best, bad = vf, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    train_s = time.time() - t0
    model.load_state_dict(best_state)
    y_te = D["test"].y.values
    m, preds = eval_all(lambda t: small_predict(model, enc, t, device), D["tests"], y_te, names)
    n_par = sum(p.numel() for p in model.parameters())
    sz = size_mb(model.state_dict())
    model.cpu().eval()
    lat = cpu_latency(lambda t: small_predict(model, enc, t, torch.device("cpu")), D["tests"]["clean"], args.lat_n)
    r = {"tag": tag, "variant": variant, "kind": kind, "seed": seed, "metrics": m, "preds": preds,
         "history": hist, "best_val_f1": best, "epochs_run": len(hist), "params_M": n_par / 1e6,
         "size_MB": sz, "lat_ms": lat[0], "lat_p95": lat[1], "train_s": train_s}
    # INT8 dynamic quantisation of the proposed model
    if kind == "tamlite" and variant == "TamLite-KD" and tag == "TamLite-KD":
        try:
            from torch.ao.quantization import quantize_dynamic
            q = quantize_dynamic(model, {nn.Linear, nn.GRU}, dtype=torch.qint8)
            # also store embeddings in fp16 for size (computed in fp32 at runtime)
            mq, pq = eval_all(lambda t: small_predict(q, enc, t, torch.device("cpu")), D["tests"], y_te, names)
            qsd = q.state_dict()
            half = {k: (v.half() if torch.is_tensor(v) and v.dtype == torch.float32 and "emb" in k else v)
                    for k, v in qsd.items()}
            latq = cpu_latency(lambda t: small_predict(q, enc, t, torch.device("cpu")), D["tests"]["clean"], args.lat_n)
            r["int8"] = {"metrics": mq, "preds": pq, "size_MB": size_mb(half), "lat_ms": latq[0], "lat_p95": latq[1]}
        except Exception as e:  # noqa
            r["int8_error"] = str(e)
        torch.save(model.state_dict(), os.path.join(d, "tamlite_kd.pt"))
    jdump(r, os.path.join(d, "result.json"))
    log(f"{tag} s{seed}: clean F1={m['clean']['macro_f1']:.4f} obf_med={m['obf_med']['macro_f1']:.4f} "
        f"obf_high={m['obf_high']['macro_f1']:.4f} ({len(hist)} ep, {train_s:.0f}s)")
    return r


# ----------------------------------------------------------------------------- stats
def paired_bootstrap(y, pa, pb, n=1000, seed=0):
    """Macro-F1 difference A-B with 95% CI and one-sided p (P[diff<=0])."""
    rng = np.random.default_rng(seed)
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    obs = f1_score(y, pa, average="macro") - f1_score(y, pb, average="macro")
    ds = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        ds.append(f1_score(y[i], pa[i], average="macro") - f1_score(y[i], pb[i], average="macro"))
    ds = np.array(ds)
    return {"diff": float(obs), "ci_low": float(np.percentile(ds, 2.5)),
            "ci_high": float(np.percentile(ds, 97.5)),
            "p_value": float(min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean())))}  # two-sided


def ms(vals, d=4):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "", None, None
    m, s = float(np.mean(vals)), float(np.std(vals))
    return (f"{m:.{d}f} ± {s:.{d}f}" if len(vals) > 1 else f"{m:.{d}f}"), m, s


def latex_table(df, caption, label):
    cols = list(df.columns)
    lines = ["\\begin{table}[ht]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{" + "l" + "c" * (len(cols) - 1) + "}", "\\hline",
             " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\", "\\hline"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(v).replace("±", "$\\pm$").replace("_", "\\_").replace("%", "\\%")
                                .replace("&", "\\&") for v in r.values) + " \\\\")
    lines += ["\\hline", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- reporting
def report(D, classical, tfs, teacher_ens, smalls, args):
    names, y_te = D["names"], D["test"].y.values
    conds = ["clean", "obf_low", "obf_med", "obf_high"]
    UCONDS = ["unsmix_med", "unsmix_high"]
    rows, curves, per_attack = [], {}, {}

    def add(model, rs, params, size, lat, kind):
        row = {"Model": model, "Type": kind, "Params (M)": f"{params:.2f}", "Size (MB)": f"{size:.1f}",
               "CPU latency (ms)": f"{lat:.2f}" if lat is not None else "-"}
        for c in conds + UCONDS:
            row[f"F1 {c}"] = ms([r[c]["macro_f1"] for r in rs])[0]
        row["Worst seen attack"] = ms([min(r[f"atk_{a}"]["macro_f1"] for a in ATTACKS) for r in rs])[0]
        row["Worst unseen attack"] = ms([min(r[f"uns_{a}"]["macro_f1"] for a in UNSEEN) for r in rs])[0]
        cl = ms([r["clean"]["macro_f1"] for r in rs])[1]
        md = ms([r["obf_med"]["macro_f1"] for r in rs])[1]
        row["Drop@med (%)"] = f"{(cl - md) / cl * 100:.1f}" if cl else "-"
        row["Acc clean"] = ms([r["clean"]["acc"] for r in rs])[0]
        row["W-F1 clean"] = ms([r["clean"]["weighted_f1"] for r in rs])[0]
        rows.append(row)
        curves[model] = [ms([r[c]["macro_f1"] for r in rs])[1] for c in conds]
        per_attack[model] = {**{a: ms([r[f"atk_{a}"]["macro_f1"] for r in rs])[1] for a in ATTACKS},
                             **{a + "*": ms([r[f"uns_{a}"]["macro_f1"] for r in rs])[1] for a in UNSEEN}}

    for nm, r in classical.items():
        add(nm, [r["metrics"]], r["params_M"], r["size_MB"], r["lat_ms"], "Classical")
    if "BiLSTM" in smalls:
        R = smalls["BiLSTM"]
        add("Word-BiLSTM", [r["metrics"] for r in R], R[0]["params_M"], R[0]["size_MB"],
            np.mean([r["lat_ms"] for r in R]), "Neural")
    for nm, R in tfs.items():
        add(nm.split("/")[-1], [r["metrics"] for r in R], R[0]["params_M"], R[0]["size_MB"],
            np.mean([r["lat_ms"] for r in R]), R[0]["role"].capitalize())
    if teacher_ens is not None:
        add("Teacher ensemble", [teacher_ens["metrics"]], teacher_ens["params_M"], teacher_ens["size_MB"],
            teacher_ens["lat_ms"], "Teacher")
    for v in ["S0_CE", "TamLite-KD"]:
        if v in smalls:
            R = smalls[v]
            nm = "TamLite (no KD, no aug)" if v == "S0_CE" else "TamLite-KD (proposed)"
            add(nm, [r["metrics"] for r in R], R[0]["params_M"], R[0]["size_MB"],
                np.mean([r["lat_ms"] for r in R]), "Student")
    Rq = [r["int8"] for r in smalls.get("TamLite-KD", []) if "int8" in r]
    if Rq:
        add("TamLite-KD INT8 (proposed)", [r["metrics"] for r in Rq], smalls["TamLite-KD"][0]["params_M"],
            Rq[0]["size_MB"], np.mean([r["lat_ms"] for r in Rq]), "Student")
    main = pd.DataFrame(rows)
    main.to_csv(os.path.join(OUT, "table_main_results.csv"), index=False)

    # ablation
    ab = []
    for v in VARIANTS:
        if v not in smalls:
            continue
        R = smalls[v]
        c = VARIANTS[v]
        row = {"Variant": v, "Aug": "✓" if c["aug"] else "✗", "KD": "✓" if c["kd"] else "✗",
               "KD target (noisy input)": c["kd_src"] if (c["kd"] and c["aug"]) else "-",
               "Consistency": "✓" if c["cons"] else "✗"}
        for cnd in conds + UCONDS:
            row[f"F1 {cnd}"] = ms([r["metrics"][cnd]["macro_f1"] for r in R])[0]
        row["Avg attack F1"] = ms([np.mean([r["metrics"][f"atk_{a}"]["macro_f1"] for a in ATTACKS]) for r in R])[0]
        row["Avg unseen F1"] = ms([np.mean([r["metrics"][f"uns_{a}"]["macro_f1"] for a in UNSEEN]) for r in R])[0]
        ab.append(row)
    if "TamLite-KD|single" in smalls:
        R = smalls["TamLite-KD|single"]
        row = {"Variant": "TamLite-KD (single teacher)", "Aug": "✓", "KD": "✓",
               "KD target (noisy input)": "clean", "Consistency": "✓"}
        for cnd in conds + UCONDS:
            row[f"F1 {cnd}"] = ms([r["metrics"][cnd]["macro_f1"] for r in R])[0]
        row["Avg attack F1"] = ms([np.mean([r["metrics"][f"atk_{a}"]["macro_f1"] for a in ATTACKS]) for r in R])[0]
        row["Avg unseen F1"] = ms([np.mean([r["metrics"][f"uns_{a}"]["macro_f1"] for a in UNSEEN]) for r in R])[0]
        ab.append(row)
    abl = pd.DataFrame(ab)
    abl.to_csv(os.path.join(OUT, "table_ablation.csv"), index=False)

    pa = pd.DataFrame(per_attack).T.round(4)
    pa.to_csv(os.path.join(OUT, "table_per_attack.csv"))

    # significance (seed = first seed run of the proposed model)
    sig = {}
    if "TamLite-KD" in smalls:
        P = smalls["TamLite-KD"][0]["preds"]
        comps = {}
        if "S0_CE" in smalls:
            comps["TamLite (no KD, no aug)"] = smalls["S0_CE"][0]["preds"]
        for nm, r in classical.items():
            comps[nm] = r["preds"]
        if "BiLSTM" in smalls:
            comps["Word-BiLSTM"] = smalls["BiLSTM"][0]["preds"]
        for nm, R in tfs.items():
            comps[nm.split("/")[-1]] = R[0]["preds"]
        for nm, Q in comps.items():
            sig[nm] = {c: paired_bootstrap(y_te, P[c], Q[c], n=args.boot) for c in ["clean", "obf_med", "obf_high"] + UCONDS}
        jdump(sig, os.path.join(OUT, "significance_bootstrap.json"))
        srows = [{"Proposed vs": nm, **{f"{c} ΔF1 [95% CI] (p)": f"{v['diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] (p={v['p_value']:.3f})"
                                         for c, v in d.items()}} for nm, d in sig.items()]
        pd.DataFrame(srows).to_csv(os.path.join(OUT, "table_significance.csv"), index=False)

        # per-class report + confusion + errors for proposed (first seed)
        rep = classification_report(y_te, P["clean"], target_names=names, digits=4, output_dict=True, zero_division=0)
        jdump(rep, os.path.join(OUT, "proposed_classification_report.json"))
        cm = confusion_matrix(y_te, P["clean"], labels=list(range(len(names))))
        pd.DataFrame(cm, index=names, columns=names).to_csv(os.path.join(OUT, "proposed_confusion_matrix.csv"))
        wrong = [i for i, (a, b) in enumerate(zip(y_te, P["clean"])) if a != b]
        pd.DataFrame({"text": [D["tests"]["clean"][i] for i in wrong],
                      "true": [names[y_te[i]] for i in wrong],
                      "pred": [names[P["clean"][i]] for i in wrong]}).to_csv(
            os.path.join(OUT, "proposed_errors.csv"), index=False, encoding="utf-8-sig")
        # robust-gain examples: proposed right on obf_med where S0 wrong
        if "S0_CE" in smalls:
            S = smalls["S0_CE"][0]["preds"]["obf_med"]
            gi = [i for i in range(len(y_te)) if P["obf_med"][i] == y_te[i] and S[i] != y_te[i]][:100]
            pd.DataFrame({"clean": [D["tests"]["clean"][i] for i in gi],
                          "obfuscated": [D["tests"]["obf_med"][i] for i in gi],
                          "true": [names[y_te[i]] for i in gi]}).to_csv(
                os.path.join(OUT, "robust_gain_examples.csv"), index=False, encoding="utf-8-sig")

    # latex
    with open(os.path.join(OUT, "tables.tex"), "w", encoding="utf-8") as f:
        keep = ["Model", "Params (M)", "Size (MB)", "CPU latency (ms)", "F1 clean", "F1 obf_med", "F1 obf_high", "F1 unsmix_med", "F1 unsmix_high"]
        f.write(latex_table(main[keep], "Comparison with baselines and teachers (macro-F1).", "tab:main") + "\n\n")
        if len(abl):
            f.write(latex_table(abl, "Ablation of TamLite-KD components (macro-F1, mean $\\pm$ std over seeds).", "tab:ablation") + "\n\n")
        f.write(latex_table(pa.reset_index().rename(columns={"index": "Model"}),
                            "Macro-F1 under each obfuscation attack (medium intensity; * = unseen in training).", "tab:attacks") + "\n")

    figures(main, curves, per_attack, D, smalls, names)
    summary(main, abl, sig, D, args)
    return main, abl


def figures(main, curves, per_attack, D, smalls, names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fd = os.path.join(OUT, "figures"); os.makedirs(fd, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    # robustness curve
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = ["Clean", "Low", "Medium", "High"]
    for nm, v in curves.items():
        lw = 2.6 if "proposed" in nm else 1.2
        ax.plot(xs, v, marker="o", lw=lw, label=nm)
    ax.set_xlabel("Obfuscation intensity"); ax.set_ylabel("Macro-F1"); ax.grid(alpha=.3)
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(os.path.join(fd, "fig_robustness_curve.png"), dpi=300); plt.close(fig)
    # efficiency scatter
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, r in main.iterrows():
        try:
            s, f1 = float(r["Size (MB)"]), float(str(r["F1 clean"]).split()[0])
        except ValueError:
            continue
        ax.scatter(s, f1, s=60 if "proposed" in r["Model"] else 30, marker="*" if "proposed" in r["Model"] else "o")
        ax.annotate(r["Model"], (s, f1), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("Model size (MB, log scale)"); ax.set_ylabel("Clean macro-F1"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(fd, "fig_efficiency.png"), dpi=300); plt.close(fig)
    # per-attack grouped bars
    sel = [m for m in per_attack if any(k in m for k in ["proposed", "Teacher ensemble", "Char", "no KD"]) and "INT8" not in m]
    AK = ATTACKS + [a + "*" for a in UNSEEN]
    if sel:
        fig, ax = plt.subplots(figsize=(10, 4))
        w = 0.8 / len(sel)
        for i, m in enumerate(sel):
            ax.bar(np.arange(len(AK)) + i * w, [per_attack[m][a] for a in AK], w, label=m)
        ax.axvline(len(ATTACKS) - 0.1, color="grey", ls="--", lw=1)
        ax.set_xticks(np.arange(len(AK)) + 0.4 - w / 2); ax.set_xticklabels(AK, rotation=25)
        ax.set_ylim(0.5, None)
        ax.set_ylabel("Macro-F1"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(fd, "fig_per_attack.png"), dpi=300); plt.close(fig)
    # confusion matrix
    p = os.path.join(OUT, "proposed_confusion_matrix.csv")
    if os.path.exists(p):
        cm = pd.read_csv(p, index_col=0).values
        fig, ax = plt.subplots(figsize=(4.5 if len(names) <= 2 else 7, 4 if len(names) <= 2 else 6))
        ax.imshow(cm, cmap="Blues")
        short = [n.replace("Offensive_Targeted_Insult_", "OTI-").replace("Offensive_", "Off-") for n in names]
        ax.set_xticks(range(len(names))); ax.set_xticklabels(short, rotation=30, ha="right")
        ax.set_yticks(range(len(names))); ax.set_yticklabels(short)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        fig.tight_layout(); fig.savefig(os.path.join(fd, "fig_confusion_proposed.png"), dpi=300); plt.close(fig)
    # training curve
    if "TamLite-KD" in smalls:
        h = smalls["TamLite-KD"][0]["history"]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot([x["epoch"] for x in h], [x["train_loss"] for x in h], label="Train loss")
        ax2 = ax.twinx(); ax2.plot([x["epoch"] for x in h], [x["val_macro_f1"] for x in h], color="C1", label="Val macro-F1")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax2.set_ylabel("Val macro-F1")
        fig.legend(fontsize=7, loc="center right"); fig.tight_layout()
        fig.savefig(os.path.join(fd, "fig_training_curve.png"), dpi=300); plt.close(fig)


def summary(main, abl, sig, D, args):
    L = ["# TamLite-KD results summary", "",
         f"Generated: {time.strftime('%Y-%m-%d %H:%M')}  |  task: {args.task}  |  seeds: {args.seeds}", ""]
    if args.smoke:
        L += ["**SMOKE TEST ON SYNTHETIC DATA – NUMBERS ARE MEANINGLESS. DO NOT REPORT.**", ""]
    st = jload(os.path.join(OUT, "data_stats.json"))
    L += [f"Data: {st['info'].get('source')}  ({st['info'].get('split_note', '')})",
          f"Train/Val/Test: {st['train']['n']}/{st['val']['n']}/{st['test']['n']}", "",
          "## Main results", main.to_markdown(index=False) if hasattr(main, "to_markdown") else main.to_string(), ""]
    if len(abl):
        L += ["## Ablation", abl.to_string(index=False), ""]
    if sig:
        L += ["## Paired bootstrap (proposed minus baseline, macro-F1)"]
        for nm, d in sig.items():
            L.append(f"- vs {nm}: " + "; ".join(f"{c}: {v['diff']:+.4f} (p={v['p_value']:.3f})" for c, v in d.items()))
    with open(os.path.join(OUT, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ----------------------------------------------------------------------------- main
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--task", choices=["binary", "fine"], default="binary")
    ap.add_argument("--teachers", default="google/muril-base-cased,xlm-roberta-base")
    ap.add_argument("--tf_baselines", default="bert-base-multilingual-cased")
    ap.add_argument("--teacher_mode", choices=["ensemble", "single"], default="ensemble")
    ap.add_argument("--seeds", default="42,43,44", help="seeds for student / BiLSTM runs")
    ap.add_argument("--tf_seeds", default="42", help="seeds for transformer runs")
    ap.add_argument("--base_seed", type=int, default=42)
    ap.add_argument("--tf_epochs", type=int, default=3)
    ap.add_argument("--lr_tf", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--small_epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch_small", type=int, default=64)
    ap.add_argument("--lr_small", type=float, default=2e-3)
    ap.add_argument("--buckets", type=int, default=2 ** 15)
    ap.add_argument("--max_chars", type=int, default=300)
    ap.add_argument("--max_words", type=int, default=96)
    ap.add_argument("--kd_alpha", type=float, default=0.5)
    ap.add_argument("--kd_T", type=float, default=2.0)
    ap.add_argument("--cons_lambda", type=float, default=0.5)
    ap.add_argument("--lat_n", type=int, default=200)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.teachers, args.tf_baselines = "tiny-local-a,tiny-local-b", "tiny-local-c"
        args.seeds, args.tf_epochs, args.small_epochs, args.lat_n, args.boot = "42,43", 3, 4, 20, 100
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import sklearn, transformers
    env = {"python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__,
           "sklearn": sklearn.__version__, "platform": platform.platform(),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "none",
           "cpu_threads": os.cpu_count()}
    jdump(env, os.path.join(OUT, "env.json"))
    jdump(vars(args), os.path.join(OUT, "config.json"))
    log(f"device={device} gpu={env['gpu']}  out={OUT}")
    T0 = time.time()

    D = prepare_data(args)
    st = jload(os.path.join(OUT, "data_stats.json"))
    log(f"data: train={st['train']['n']} val={st['val']['n']} test={st['test']['n']} labels={D['names']}")

    classical = run_classical(D, args)
    seeds = [int(s) for s in args.seeds.split(",")]
    tf_seeds = [int(s) for s in args.tf_seeds.split(",")]

    tfs, teachers = {}, []
    for nm in [t for t in args.teachers.split(",") if t]:
        tfs[nm] = [train_hf(nm, D, args, s, device, "teacher") for s in tf_seeds]
        teachers.append(tfs[nm][0])
    for nm in [t for t in args.tf_baselines.split(",") if t]:
        tfs[nm] = [train_hf(nm, D, args, s, device, "baseline") for s in tf_seeds]

    # teacher ensemble = mean of softmax probabilities (stored as log-probs)
    def lp(x):
        return torch.log_softmax(torch.tensor(x), -1).numpy()

    def ens(key):
        return np.log(np.mean([np.exp(lp(t["logits"][key])) for t in teachers], 0) + 1e-9)
    y_te = D["test"].y.values
    teacher_ens, ens_logits = None, None
    if teachers:
        ens_logits = {k: ens(k) for k in ["train_clean", "train_noisy"]}
        best_single = max(teachers, key=lambda t: t["best_val_f1"])
        single_logits = {k: best_single["logits"][k] for k in ["train_clean", "train_noisy"]}
        if len(teachers) > 1:
            mt = {c: metrics(y_te, ens(f"test_{c}").argmax(1), D["names"]) for c in D["tests"]}
            teacher_ens = {"metrics": mt, "params_M": sum(t["params_M"] for t in teachers),
                           "size_MB": sum(t["size_MB"] for t in teachers),
                           "lat_ms": sum(t["lat_ms"] for t in teachers)}
            log(f"Teacher ensemble clean F1={mt['clean']['macro_f1']:.4f}")
        teacher_main = ens_logits if (args.teacher_mode == "ensemble" and len(teachers) > 1) else single_logits
        log(f"KD teacher: {'ensemble of ' + str(len(teachers)) if teacher_main is ens_logits else best_single['name']}")
    else:
        teacher_main = single_logits = None
    smalls = {}
    smalls["BiLSTM"] = [train_small("bilstm", "S0_CE", D, args, s, device, tag="BiLSTM") for s in seeds]
    for v in VARIANTS:
        if VARIANTS[v]["kd"] and not teachers:
            continue
        smalls[v] = [train_small("tamlite", v, D, args, s, device, teacher=teacher_main, tag=v) for s in seeds]
    if teachers and len(teachers) > 1:
        smalls["TamLite-KD|single"] = [train_small("tamlite", "TamLite-KD", D, args, s, device,
                                                   teacher=single_logits, tag="TamLite-KD|single") for s in seeds]
    report(D, classical, tfs, teacher_ens, smalls, args)
    log(f"DONE in {(time.time() - T0) / 60:.1f} min. See {OUT}/SUMMARY.md")


if __name__ == "__main__":
    main()
