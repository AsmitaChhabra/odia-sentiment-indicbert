"""
Error-pattern summary for Stage 3 (native Odia fine-tuning).

Input
  analysis/fixed_by_native_training.csv   45 test comments that the Stage 1/2 model
                                          got wrong and the Stage 3 model got right
                                          (written by analysis_native_odia.py)
  analysis/error_patterns_fixed.csv       our manual tags: one pattern per comment,
                                          keyed by id, plus why Stage 2 failed

Output
  analysis/error_pattern_summary.txt      counts per pattern (with label split)
                                          and up to 3 example comments per pattern

How the tags were made (manual step, not automatic):
  1. Take every comment in fixed_by_native_training.csv (45; guidelines ask for >= 30).
  2. Read each comment and note what makes it hard for a model trained on
     machine-translated tweets.
  3. Give each comment ONE main pattern (the strongest reason), so counts add up to 45.
  4. Count the comments per pattern and pick 2-3 clear examples per pattern.

Usage
  python error_pattern_summary.py --analysis_dir native_odia_results_3rd_task/analysis
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis_dir", default="analysis")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    fixed = pd.read_csv(os.path.join(args.analysis_dir, "fixed_by_native_training.csv"))
    tags = pd.read_csv(os.path.join(args.analysis_dir, "error_patterns_fixed.csv"))

    # every fixed comment must have exactly one tag, and nothing extra
    missing = set(fixed["id"]) - set(tags["id"])
    extra = set(tags["id"]) - set(fixed["id"])
    assert not missing, f"untagged comments: {sorted(missing)}"
    assert not extra, f"tags for comments not in the fixed list: {sorted(extra)}"
    assert tags["id"].is_unique, "a comment has more than one tag"

    df = fixed.merge(tags[["id", "pattern", "why_stage2_failed"]], on="id")
    counts = (df.groupby("pattern")["label"].value_counts().unstack(fill_value=0))
    counts["total"] = counts.sum(axis=1)
    counts = counts.sort_values("total", ascending=False)

    lines = [
        "ERROR PATTERNS: comments wrong at Stage 2 and right at Stage 3",
        f"Total comments analysed: {len(df)} "
        f"({(df.label == 'negative').sum()} negative, {(df.label == 'positive').sum()} positive)",
        "Each comment has ONE main pattern, so the counts add up to the total.",
        "",
        counts.to_string(),
        "",
    ]
    for pattern in counts.index:
        sub = df[df.pattern == pattern]
        lines.append(f"=== {pattern}: {len(sub)} comments")
        lines.append(f"Why Stage 2 failed: {sub.why_stage2_failed.iloc[0]}")
        for _, r in sub.head(args.examples).iterrows():
            lines.append(f"  [{r.label}] {str(r.text).replace(chr(10), ' ')}")
        lines.append("")

    out = os.path.join(args.analysis_dir, "error_pattern_summary.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
