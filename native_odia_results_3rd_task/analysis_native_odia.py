"""
Extra analysis for the Native Odia sentiment experiment (Stage 3), for the
rubric items "error bars", "honest ablation" and "error analysis".

Reads only files that already exist; the test set is used for reporting only.

  1. Bootstrap 95% confidence intervals (10,000 resamples of the 255 test
     items) for accuracy and macro-F1 of the Stage 3 model, of the Stage 1
     (benchmark-trained) model, and of the paired difference between them.
  2. Ablation: training-set size. Fresh pretrained IndicBERTv2 fine-tuned on
     25 / 50 / 75 / 100 % of the SAME train split (same validation split,
     Task 1 settings: lr 3e-5, batch 32, 5 epochs, patience 5, seeds 42 and 43), scored on the test set after all
     training. Skip with --skip_ablation.
  3. Error analysis: every misclassified test sentence for both models, and
     accuracy by slice (emoji, Latin letters / code-mixing, length,
     annotator), plus which Stage 1 errors Stage 3 fixed.

Run from ~/Group1/native_odia_sentiment_experiment after the main run:

    nohup python3 analysis_native_odia.py \
        --stage1_preds ~/Group1/native_odia_predictions.csv \
        > logs/analysis_native_odia.log 2>&1 &
    tail -f logs/analysis_native_odia.log
"""

import argparse
import json
import math
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

ORIGINAL_MODEL = "ai4bharat/IndicBERTv2-MLM-only"
LABEL2ID = {"negative": 0, "positive": 1}
ID2LABEL = {0: "negative", 1: "positive"}
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️]")
LATIN = re.compile(r"[A-Za-z]")
ODIA = re.compile(r"[଀-୿]")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp_dir", default=".", help="Stage 3 experiment folder (contains results/ and data/)")
    p.add_argument("--test_file", default="data/01_sentiment_groups_1_8_test.jsonl")
    p.add_argument("--stage1_preds", default=None,
                   help="native_odia_predictions.csv written by evaluate_native_odia.py (Stage 1 model)")
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    p.add_argument("--skip_ablation", action="store_true")
    p.add_argument("--min_free_gb", type=float, default=6.0)
    p.add_argument("--model_name", default=ORIGINAL_MODEL)
    p.add_argument("--allow_other_model", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--allow_cpu", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--epochs", type=int, default=5)
    return p.parse_args()


def log(*a):
    print(*a, flush=True)


def metrics(y, p):
    return accuracy_score(y, p), f1_score(y, p, average="macro")


def bootstrap(y, preds, n_boot, seed=0):
    """preds: dict name -> predictions. Returns CIs per model and for paired differences."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {}
    stats = {}
    for name, p in preds.items():
        acc = np.empty(n_boot); f1 = np.empty(n_boot)
        for b in range(n_boot):
            yi, pi = y[idx[b]], p[idx[b]]
            acc[b] = (yi == pi).mean()
            f1[b] = f1_score(yi, pi, average="macro", zero_division=0)
        stats[name] = (acc, f1)
        a, f = metrics(y, p)
        out[name] = {"accuracy": a, "accuracy_ci95": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
                     "macro_f1": f, "macro_f1_ci95": [float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))]}
    names = list(preds)
    if len(names) == 2:
        (a1, f1_1), (a2, f1_2) = stats[names[0]], stats[names[1]]
        da, df = a2 - a1, f1_2 - f1_1
        out[f"{names[1]} minus {names[0]}"] = {
            "accuracy_diff": out[names[1]]["accuracy"] - out[names[0]]["accuracy"],
            "accuracy_diff_ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
            "macro_f1_diff": out[names[1]]["macro_f1"] - out[names[0]]["macro_f1"],
            "macro_f1_diff_ci95": [float(np.percentile(df, 2.5)), float(np.percentile(df, 97.5))],
            "share_of_resamples_with_gain": float((da > 0).mean()),
        }
    return out


def slice_table(df, pred_cols):
    df = df.copy()
    df["has_emoji"] = df["text"].apply(lambda t: bool(EMOJI.search(t)))
    df["has_latin"] = df["text"].apply(lambda t: bool(LATIN.search(t)))
    df["n_chars"] = df["text"].str.len()
    q = df["n_chars"].quantile([1 / 3, 2 / 3]).tolist()
    df["length"] = pd.cut(df["n_chars"], [-1, q[0], q[1], 10 ** 6],
                          labels=[f"short (<= {int(q[0])} chars)", f"medium", f"long (> {int(q[1])} chars)"])
    rows = []
    for col, name in [("label", "true label"), ("has_emoji", "contains emoji"),
                      ("has_latin", "contains Latin letters (code-mixed / romanised)"),
                      ("length", "length"), ("annotator_id", "annotator")]:
        if col not in df:
            continue
        for val, g in df.groupby(col, observed=True):
            r = {"slice": name, "value": str(val), "n": len(g)}
            for pc, pname in pred_cols.items():
                r[f"{pname} acc"] = round(float((g[pc] == g["y"]).mean()), 4)
            rows.append(r)
    return pd.DataFrame(rows)


def run_ablation(args, exp, test_df, res_dir):
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)
    from sklearn.model_selection import train_test_split

    if args.model_name != ORIGINAL_MODEL and not args.allow_other_model:
        sys.exit(f"Ablation must use {ORIGINAL_MODEL}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        log(f"GPU free {free/1e9:.1f} GB of {total/1e9:.1f} GB")
        if free / 1e9 < args.min_free_gb:
            sys.exit(f"Only {free/1e9:.1f} GB GPU memory free; not starting the ablation.")
        fp16 = True
    elif args.allow_cpu:
        fp16 = False
    else:
        sys.exit("No CUDA GPU detected.")

    tr = pd.read_csv(os.path.join(exp, "results", "train_split.csv"))
    va = pd.read_csv(os.path.join(exp, "results", "val_split.csv"))
    for d in (tr, va):
        d["label"] = d["label"].map(LABEL2ID).astype(int)
    log(f"Ablation uses the saved Stage 3 split: train {len(tr)}, validation {len(va)}")

    tok = AutoTokenizer.from_pretrained(args.model_name)
    enc = lambda b: tok(b["text"], truncation=True, max_length=128)
    val_ds = Dataset.from_pandas(va[["text", "label"]]).map(enc, batched=True)
    collator = DataCollatorWithPadding(tokenizer=tok)
    tmp_root = os.path.join(exp, "checkpoints", "ablation_tmp")

    def cm(ev):
        lg, lb = ev
        pr = np.argmax(lg, -1)
        return {"accuracy": accuracy_score(lb, pr), "f1_macro": f1_score(lb, pr, average="macro")}

    rows, saved = [], []
    for frac in args.fractions:
        sub = tr if frac >= 1.0 else train_test_split(tr, train_size=frac, stratify=tr["label"], random_state=42)[0]
        tr_ds = Dataset.from_pandas(sub[["text", "label"]].reset_index(drop=True)).map(enc, batched=True)
        for seed in args.seeds:
            log(f"\n--- Ablation: {frac:.0%} of train ({len(sub)} sentences), seed {seed}, fresh pretrained weights ---")
            set_seed(seed)
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_name, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)
            out = os.path.join(tmp_root, f"f{int(frac*100)}_s{seed}")
            steps = math.ceil(len(tr_ds) / 32) * args.epochs
            ta = TrainingArguments(output_dir=out, learning_rate=3e-5, weight_decay=0.01,
                                   warmup_steps=0.1, per_device_train_batch_size=32,
                                   per_device_eval_batch_size=64, num_train_epochs=args.epochs,
                                   eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
                                   load_best_model_at_end=True, metric_for_best_model="f1_macro",
                                   logging_strategy="epoch", fp16=fp16, seed=seed, report_to="none")
            trainer = Trainer(model=model, args=ta, train_dataset=tr_ds, eval_dataset=val_ds,
                              processing_class=tok, data_collator=collator, compute_metrics=cm,
                              callbacks=[EarlyStoppingCallback(early_stopping_patience=5)])
            trainer.train()
            best_dir = os.path.join(out, "best")
            trainer.save_model(best_dir)
            ev = [h for h in trainer.state.log_history if "eval_f1_macro" in h]
            best = max(ev, key=lambda h: h["eval_f1_macro"])
            saved.append((frac, seed, len(sub), best_dir, best))
            del trainer, model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # all training done -> now score the test set
    log("\nAll ablation training finished; scoring test set.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts, y = test_df["text"].tolist(), test_df["y"].to_numpy()
    probs = {}
    for frac, seed, n, d, best in saved:
        m = AutoModelForSequenceClassification.from_pretrained(d).to(dev).eval()
        ps = []
        for i in range(0, len(texts), 64):
            e = tok(texts[i:i + 64], truncation=True, max_length=128, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                ps.append(torch.softmax(m(**e).logits.float(), -1).cpu().numpy())
        p = np.concatenate(ps)
        probs[(frac, seed)] = p
        a, f = metrics(y, p.argmax(1))
        rows.append({"fraction": frac, "n_train": n, "seed": seed, "best_epoch": best["epoch"],
                     "val_macro_f1": round(best["eval_f1_macro"], 4), "test_accuracy": round(a, 4),
                     "test_macro_f1": round(f, 4)})
        del m
    for frac in args.fractions:
        avg = np.mean([probs[(frac, s)] for s in args.seeds], axis=0)
        a, f = metrics(y, avg.argmax(1))
        n = [r["n_train"] for r in rows if r["fraction"] == frac][0]
        rows.append({"fraction": frac, "n_train": n, "seed": "ensemble", "best_epoch": "",
                     "val_macro_f1": "", "test_accuracy": round(a, 4), "test_macro_f1": round(f, 4)})
    shutil.rmtree(tmp_root, ignore_errors=True)
    abl = pd.DataFrame(rows)
    abl.to_csv(os.path.join(res_dir, "ablation_training_size.csv"), index=False)
    return abl


def main():
    args = parse_args()
    exp = os.path.abspath(os.path.expanduser(args.exp_dir))
    res_dir = os.path.join(exp, "results", "analysis")
    os.makedirs(res_dir, exist_ok=True)
    lines = ["NATIVE ODIA SENTIMENT -- EXTRA ANALYSIS (error bars, ablation, error analysis)", "=" * 70]

    # ---------- load predictions ----------
    test = pd.read_json(os.path.join(exp, args.test_file), lines=True)
    s3 = pd.read_csv(os.path.join(exp, "results", "test_predictions.csv"))
    df = test[["id", "text", "label", "annotator_id", "url"]].merge(
        s3[["id", "predicted_label", "prob_positive_final"]], on="id", how="inner", validate="one_to_one")
    assert len(df) == len(test) == 255 or len(df) == len(test), "Stage 3 predictions do not cover the test set"
    df["y"] = df["label"].map(LABEL2ID)
    df["pred_s3"] = df["predicted_label"].map(LABEL2ID)
    pred_cols = {"pred_s3": "Stage 3"}
    preds = {}

    if args.stage1_preds and os.path.exists(os.path.expanduser(args.stage1_preds)):
        s1 = pd.read_csv(os.path.expanduser(args.stage1_preds))
        s1 = s1.rename(columns={"prob_positive": "prob_positive_s1"})
        s1["pred_s1"] = s1["predicted_label"].str.lower().map(LABEL2ID)
        s1["text_key"] = s1["text"].astype(str).str.strip()
        df["text_key"] = df["text"].astype(str).str.strip()
        df = df.merge(s1[["text_key", "pred_s1", "prob_positive_s1"]].drop_duplicates("text_key"),
                      on="text_key", how="left")
        matched = df["pred_s1"].notna().sum()
        log(f"Stage 1 predictions matched for {matched} of {len(df)} test sentences")
        if matched == len(df):
            df["pred_s1"] = df["pred_s1"].astype(int)
            pred_cols = {"pred_s1": "Stage 1", "pred_s3": "Stage 3"}
            preds["Stage 1 (benchmark-trained)"] = df["pred_s1"].to_numpy()
        else:
            log("WARNING: not every sentence matched; Stage 1 comparison skipped.")
    else:
        log("No Stage 1 predictions file given/found; Stage 1 comparison skipped.")
    preds["Stage 3 (native-trained)"] = df["pred_s3"].to_numpy()
    y = df["y"].to_numpy()

    # ---------- 1. bootstrap ----------
    log(f"\n=== 1. Bootstrap ({args.n_boot} resamples) ===")
    boot = bootstrap(y, preds, args.n_boot)
    with open(os.path.join(res_dir, "bootstrap_ci.json"), "w") as f:
        json.dump(boot, f, indent=2)
    lines += ["", f"1. BOOTSTRAP 95% CONFIDENCE INTERVALS ({args.n_boot} resamples of {len(y)} test sentences)"]
    for k, v in boot.items():
        if "accuracy_ci95" in v:
            lines.append(f"  {k:<30} acc {v['accuracy']:.4f} [{v['accuracy_ci95'][0]:.4f}, {v['accuracy_ci95'][1]:.4f}]"
                         f" | macro-F1 {v['macro_f1']:.4f} [{v['macro_f1_ci95'][0]:.4f}, {v['macro_f1_ci95'][1]:.4f}]")
        else:
            lines.append(f"  {k}: acc {v['accuracy_diff']:+.4f} [{v['accuracy_diff_ci95'][0]:+.4f}, "
                         f"{v['accuracy_diff_ci95'][1]:+.4f}] | macro-F1 {v['macro_f1_diff']:+.4f} "
                         f"[{v['macro_f1_diff_ci95'][0]:+.4f}, {v['macro_f1_diff_ci95'][1]:+.4f}] | "
                         f"gain in {v['share_of_resamples_with_gain']:.1%} of resamples")

    # ---------- 3. error analysis ----------
    log("\n=== 3. Error analysis ===")
    sl = slice_table(df, pred_cols)
    sl.to_csv(os.path.join(res_dir, "accuracy_by_slice.csv"), index=False)
    lines += ["", "3a. ACCURACY BY SLICE", sl.to_string(index=False)]

    cols = ["id", "label", "text"]
    err = df[df["pred_s3"] != df["y"]].copy()
    err["stage3_prob_positive"] = err["prob_positive_final"].round(3)
    if "pred_s1" in pred_cols:
        err["stage1_correct"] = err["pred_s1"] == err["y"]
        fixed = df[(df["pred_s1"] != df["y"]) & (df["pred_s3"] == df["y"])]
        broke = df[(df["pred_s1"] == df["y"]) & (df["pred_s3"] != df["y"])]
        both = df[(df["pred_s1"] != df["y"]) & (df["pred_s3"] != df["y"])]
        lines += ["", "3b. STAGE 1 -> STAGE 3 TRANSITIONS",
                  f"  Stage 1 wrong, Stage 3 right (fixed) : {len(fixed)} "
                  f"({(fixed['label']=='negative').sum()} negative, {(fixed['label']=='positive').sum()} positive)",
                  f"  Stage 1 right, Stage 3 wrong (broken): {len(broke)}",
                  f"  Wrong in both                         : {len(both)}"]
        fixed[cols].to_csv(os.path.join(res_dir, "fixed_by_native_training.csv"), index=False)
        s1err = df[df["pred_s1"] != df["y"]]
        s1err[cols + ["prob_positive_s1"]].to_csv(os.path.join(res_dir, "misclassified_stage1.csv"), index=False)
    err_out = err[cols + ["stage3_prob_positive"] + (["stage1_correct"] if "stage1_correct" in err else [])]
    err_out.to_csv(os.path.join(res_dir, "misclassified_stage3.csv"), index=False)
    lines += ["", f"3c. ALL {len(err)} STAGE 3 MISCLASSIFIED TEST SENTENCES (true label | P(positive) | text)"]
    for _, r in err.sort_values("label").iterrows():
        lines.append(f"  [{r['label']:<8}] p+={r['stage3_prob_positive']:.2f} | {' '.join(str(r['text']).split())}")
    if "pred_s1" in pred_cols:
        lines += ["", f"3d. ALL {len(s1err)} STAGE 1 MISCLASSIFIED (true label | fixed by Stage 3? | text)"]
        for _, r in s1err.sort_values("label").iterrows():
            lines.append(f"  [{r['label']:<8}] {'FIXED' if r['pred_s3']==r['y'] else 'still wrong'} | {' '.join(str(r['text']).split())}")

    # ---------- 2. ablation (trains; done last) ----------
    if not args.skip_ablation:
        log("\n=== 2. Ablation: training-set size ===")
        abl = run_ablation(args, exp, df, res_dir)
        lines += ["", "2. ABLATION: TRAINING-SET SIZE (fresh pretrained model each run; same val split; "
                  "test scored after all training)", abl.to_string(index=False)]

    with open(os.path.join(res_dir, "analysis_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("\n" + "\n".join(lines))
    log(f"\nSaved to {res_dir}")
    log("DONE.")


if __name__ == "__main__":
    main()
