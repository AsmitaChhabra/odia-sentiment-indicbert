# Odia Sentiment Classification using IndicBERTv2

Binary sentiment classification (positive / negative) of Odia-script text using
AI4Bharat's `ai4bharat/IndicBERTv2-MLM-only`, by **Group 1** (OdiaEval task M1,
DTSC422 project).

The project asks whether a model trained on translated Odia understands real,
native Odia, and whether training on native data closes the gap. It has three
stages:

1. **Benchmark training and evaluation:** fine-tune IndicBERTv2 on the
   Odia-script subset of IndiSentiment140 (Sentiment140 tweets translated into
   Odia), with a two-seed ensemble. Evaluate it on (a) the in-domain held-out
   test split and (b) an out-of-domain test set, IndicSentiment (Odia).
2. **Diagnose:** test the same Stage 1 model, unchanged, on the Native Odia test
   set of 255 annotated YouTube comments.
3. **Cure:** fine-tune a *fresh* copy of the pretrained IndicBERTv2 on the Native
   Odia training data with **exactly the Stage 1 training settings**, and
   evaluate it once on the unchanged Native Odia test set.

## Results at a glance

| Model (training data) | Evaluated on | Accuracy | Macro-F1 |
|---|---|---|---|
| Stage 1: IndiSentiment140 ensemble | In-domain held-out test (152,116) | 0.8223 | 0.8223 |
| Stage 1: IndiSentiment140 ensemble | Out-of-domain: IndicSentiment Odia test (998) | 0.8948 | 0.8943 |
| Stage 1: IndiSentiment140 ensemble | **Stage 2: Native Odia test (255)** | 0.7765 | 0.7571 |
| **Stage 3: Native Odia ensemble** | **Native Odia test (255)** | **0.9216** | **0.9193** |

With identical training settings, training on native Odia comments raises
accuracy on the same 255-comment test set by 14.5 percentage points over the
benchmark-trained model.

## Repository structure

| File | Stage | Purpose |
|---|---|---|
| `train_1.py` | 1 | Fine-tune on IndiSentiment140 (two seeds + ensemble); held-out test |
| `final_results.txt` | 1 | Stage 1 report |
| `evaluate_ood_indicsentiment.py` | 1 | Out-of-domain evaluation on IndicSentiment (Odia) |
| `ood_indicsentiment_results.json`, `ood_run.log` | 1 | IndicSentiment results |
| `evaluate_native_odia.py` | 2 | Evaluate the Stage 1 models on the Native Odia test set |
| `native_odia_evaluation_results.csv`, `native_odia_final.log` | 2 | Native Odia evaluation results |
| `native_odia_results_3rd_task/` | 3 | Stage 3 results: report, metrics, predictions, splits and training history |
| `native_odia_results_3rd_task/train_native_odia_3rd_task.py` | 3 | Fine-tune fresh IndicBERTv2 on Native Odia data with the Stage 1 settings |
| `native_odia_results_3rd_task/analysis_native_odia.py` | 3 | Bootstrap confidence intervals, training-size ablation, error analysis |
| `native_odia_results_3rd_task/error_pattern_summary.py` | 3 | Counts the error patterns of the 45 comments fixed by native training, with examples |
| `native_odia_results_3rd_task/analysis/` | 3 | Output of both analysis scripts |

---

## Stage 1: Benchmark training and evaluation

The model is fine-tuned on an Odia-script subset of the IndiSentiment140 dataset.
Two models are trained independently with random seeds 42 and 43, and their
softmax probabilities are averaged to produce the ensemble prediction.

### Preprocessing

The data is filtered to keep text in which more than 30% of letters are
Odia-script characters (Unicode `U+0B00` to `U+0B7F`). Exact duplicates are
removed **before** splitting, then HTML-entity artifacts and extra whitespace
are cleaned.

| Step | Rows |
|---|---|
| Rows detected as Odia script | 1,587,337 |
| Exact duplicates removed before splitting | 66,180 |
| Train / validation / test (80 / 10 / 10, stratified, seed 42) | 1,216,925 / 152,116 / 152,116 |

Dataset: https://huggingface.co/datasets/saurabh1003/IndiSentiment140

### Training settings (also used, unchanged, in Stage 3)

| Parameter | Value |
|---|---|
| Model | `ai4bharat/IndicBERTv2-MLM-only` |
| Maximum sequence length | 128 |
| Learning rate | 3e-5 |
| Optimizer | Trainer default AdamW, weight decay 0.01, warmup ratio 0.1 |
| Batch size (train / eval) | 32 / 64 |
| Epochs | 5 |
| Checkpoint selection | Best validation macro-F1 |
| Early stopping patience | 5 evaluations |
| Precision | FP16 |
| Seeds | 42, 43 (split seed 42) |

### Evaluation 1: in-domain held-out test

The 10% test split (152,116 translated tweets) was locked away before training
and never used for training or checkpoint selection.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Seed 42 | 0.8161 | – |
| Seed 43 | 0.8201 | – |
| **Ensemble** | **0.8223** | **0.8223** |

Full report: `final_results.txt`.

### Evaluation 2: out-of-domain test (IndicSentiment, Odia)

AI4Bharat's IndicSentiment Odia test split: product reviews written in English
and translated by humans; a separate dataset never seen in training. 998 of
1,000 rows have labels (506 positive, 492 negative).

| Model | Accuracy | Macro-F1 | Negative recall | Positive recall |
|---|---|---|---|---|
| Seed 42 | 0.8878 | 0.8873 | 0.835 | 0.939 |
| Seed 43 | 0.8868 | 0.8861 | 0.821 | 0.951 |
| **Ensemble** | **0.8948** | **0.8943** | 0.837 | 0.951 |

---

## Stage 2: Diagnose on native Odia comments

The Stage 1 models are applied, without further training, to the Native Odia
test set: 255 YouTube comments written by Odia speakers and annotated for
sentiment (148 positive, 107 negative).

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Seed 42 | 0.7843 | 0.7678 |
| Seed 43 | 0.7686 | 0.7461 |
| **Ensemble** | **0.7765** | **0.7571** |

Accuracy is 4.6 percentage points lower than on the model's own held-out test
set, and 11.8 points lower than on the translated IndicSentiment reviews. The
main error is negative comments predicted as positive: 44 of 107 (negative
recall 0.589).

---

## Stage 3: Fine-tuning on Native Odia data

**Script:** `native_odia_results_3rd_task/train_native_odia_3rd_task.py`

As instructed for all groups, Stage 3 uses **the same training settings as
Stage 1** for a fair comparison; only the training data changes.

- The original pretrained `ai4bharat/IndicBERTv2-MLM-only` is loaded fresh for
  each seed. No earlier fine-tuned or saved model is used.
- Only the Native Odia training file is used for training. No benchmark data is mixed in.
- Stage 1 preprocessing is applied to the training pool: the Odia-script filter,
  duplicate removal before splitting, and HTML/whitespace cleaning.
- The validation split comes from the training pool only, made with the same
  function, stratification and seed as Stage 1.
- Learning rate, batch size, epochs, maximum length, seeds, optimizer,
  checkpoint-selection metric and early-stopping patience are identical to Stage 1.
- The Native Odia test file is unchanged (not filtered or cleaned) and is scored
  once, after all training is complete.

**One unavoidable difference:** Stage 1 evaluated and saved checkpoints every
500 steps. The native training split gives only 25 steps per epoch at batch 32
(125 in 5 epochs), so an evaluation every 500 steps would never happen. Stage 3
evaluates once per epoch and still selects the checkpoint by validation macro-F1.

### Data

| Split | Total | Positive | Negative |
|---|---|---|---|
| Training file (raw) | 887 | 473 | 414 |
| After Stage 1 preprocessing | 881 | 470 | 411 |
| → Train | 792 | 423 | 369 |
| → Validation (10%) | 89 | 47 | 42 |
| Test (unchanged) | 255 | 148 | 107 |

The Odia-script filter removed 6 training comments that are mostly romanised or
code-mixed (for example "ପ୍ଲିଜ଼ govt help him immedietly"). No duplicates were
found. Checks before training found no missing text or labels, no duplicate
texts or IDs, and no texts or IDs shared between training and test. No training
text exceeded the 128-token limit.

### Results

| Model | Best epoch | Val accuracy | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|---|
| Seed 42 | 2 | 0.8427 | 0.8425 | 0.9020 | 0.9002 |
| Seed 43 | 4 | 0.8652 | 0.8647 | 0.9294 | 0.9271 |
| **Ensemble** | – | – | – | **0.9216** | **0.9193** |

Mean ± std across seeds on the test set: accuracy 0.9157 ± 0.0137, macro-F1
0.9137 ± 0.0135.

**Ensemble on the Native Odia test set (255 samples)**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.9143 | 0.8972 | 0.9057 | 107 |
| Positive | 0.9267 | 0.9392 | 0.9329 | 148 |

| | Predicted negative | Predicted positive |
|---|---|---|
| **True negative** | 96 | 11 |
| **True positive** | 9 | 139 |

Compared with the Stage 1 model on the same test set, accuracy rises from
0.7765 to 0.9216 and macro-F1 from 0.7571 to 0.9193. Correctly classified
negatives rise from 63 to 96 of 107, and positives from 135 to 139 of 148.

**Note on test vs. validation scores.** Test scores are higher than validation
scores. The validation set is small (89 samples), and the supplied test set
shares source videos with the training data (85 of 98 test videos also appear
in training), although no texts overlap. The test score may therefore be
slightly optimistic for comments on unseen topics.

**Superseded first run.** An earlier Stage 3 run (not kept in this repository)
used small-data settings (batch 16, up to 10 epochs, patience 3, a 15% grouped
validation split, no Odia-script filter) and reached 0.9216 accuracy / 0.9195
macro-F1. It was replaced by the redo above, which follows the instruction to
keep the Stage 1 settings.

### Outputs (`native_odia_results_3rd_task/`)

| File | Contents |
|---|---|
| `final_report.txt` | Readable report of settings, data counts and metrics |
| `metrics.json` | All settings and metrics in machine-readable form |
| `test_predictions.csv` | Per-sample test predictions and probabilities for each seed |
| `train_split.csv`, `val_split.csv` | Exact train/validation split with IDs |
| `training_history_seed_*.json` | Per-epoch training and validation logs |
| `analysis/` | Bootstrap 95% confidence intervals, training-size ablation, misclassified comments and accuracy by slice |
| `analysis/error_patterns_fixed.csv` | Our manual tags: each of the 45 comments wrong at Stage 2 and right at Stage 3, with one error pattern and the reason |
| `analysis/error_pattern_summary.txt` | Count per pattern (adds up to 45) and 3 example comments per pattern |

### Error analysis

We took the 45 test comments that the Stage 1 model got wrong and the Stage 3
model got right (36 negative, 9 positive; the guidelines ask for at least 30).
We read each one and tagged it with **one** main reason, so the counts add up
to 45:

| Pattern | Comments | Why the Stage 1 model failed |
|---|---|---|
| Local slang and insults | 11 | Abusive local words never seen in translated tweets |
| Sarcasm and mockery | 9 | Mild or positive words used to ridicule, often with 😂 |
| Praise using sad or negative words | 9 | Positive comments with words like tears, sorrow, poor |
| Code-mixed or romanised | 6 | English words or Odia in Roman letters carry the sentiment |
| Calls for punishment or humiliation | 6 | Demands with no explicit sentiment word |
| Criticism with no negative words | 4 | Opinion or political claim stated plainly |

The tagging is manual (`analysis/error_patterns_fixed.csv`). To check the tags
and recount:

```bash
python3 native_odia_results_3rd_task/error_pattern_summary.py \
  --analysis_dir native_odia_results_3rd_task/analysis
```

### How to run

```bash
cd ~/Group1/native_odia_sentiment_experiment
nvidia-smi        # check the GPU is free enough; the script needs at least 6 GB
nohup python3 train_native_odia_3rd_task.py \
  --train_file data/01_sentiment_groups_1_8_train.jsonl \
  --test_file  data/01_sentiment_groups_1_8_test.jsonl \
  --out_dir    ~/Group1/native_odia_task3_redo \
  > logs/train_native_odia_task3_redo.log 2>&1 &
tail -f logs/train_native_odia_task3_redo.log
```

The script refuses to run with any model other than the original pretrained
checkpoint, never resumes from earlier checkpoints, and will not overwrite an
earlier run unless `--overwrite` is given.

Requirements: Python 3, PyTorch with CUDA, `transformers` (run with 5.17.0),
`datasets`, `scikit-learn`, `pandas`, `numpy`.
