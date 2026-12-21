"""Fine-tune encoders for chemical and disease spans on BC5CDR (sentence files from tner/bc5cdr).

Written to run on a free GPU notebook as one file next to bio.py:

    python ner_train.py --data DIR --out DIR [--models a,b,c] [--seeds 0,1,2] [--epochs 5]
        [--models-dir DIR]

Model, seed and split results go to out/results.json. The run with the best validation F1 of
the best model (by mean validation F1) is saved in out/best_model. The test split is scored
once per run and is never used to choose anything.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

try:
    from medassist.nlp.bio import entity_scores
except ImportError:  # copied next to bio.py on the notebook
    from bio import entity_scores

MODELS = [
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
    "allenai/scibert_scivocab_uncased",
    "distilbert/distilbert-base-uncased",
]
MAX_LENGTH = 256


def read_split(path, id2label):
    rows = [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]
    return [(r["tokens"], [id2label[t] for t in r["tags"]]) for r in rows]


def align(word_ids, tags, label2id):
    """One label per subword: the word's label on its first subword, -100 elsewhere."""
    out, last = [], None
    for w in word_ids:
        out.append(-100 if w is None or w == last else label2id[tags[w]])
        last = w
    return out


def first_subword_tags(word_ids, label_ids, id2label, n_words):
    """Word-level predicted tags; words cut off by truncation are O."""
    tags, last = ["O"] * n_words, None
    for w, lab in zip(word_ids, label_ids, strict=True):
        if w is not None and w != last:
            tags[w] = id2label[int(lab)]
        last = w
    return tags


def encode(tokenizer, data, label2id):
    enc = tokenizer([t for t, _ in data], is_split_into_words=True, truncation=True,
                    max_length=MAX_LENGTH)  # fmt: skip
    enc["labels"] = [align(enc.word_ids(i), tags, label2id) for i, (_, tags) in enumerate(data)]
    return enc, [enc.word_ids(i) for i in range(len(data))]


class Rows:
    def __init__(self, enc):
        self.enc = enc

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        return {k: self.enc[k][i] for k in ("input_ids", "attention_mask", "labels")}


def predict_tags(trainer, enc, word_ids, data, id2label):
    import numpy as np

    logits = trainer.predict(Rows(enc)).predictions
    guessed = np.argmax(logits, axis=-1)
    return [
        first_subword_tags(word_ids[i], guessed[i][: len(word_ids[i])], id2label, len(data[i][0]))
        for i in range(len(data))
    ]


def run_one(model_id, seed, data, id2label, label2id, args, work):
    import numpy as np
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(seed)
    source = str(Path(args.models_dir) / model_id.split("/")[-1]) if args.models_dir else model_id
    tok = AutoTokenizer.from_pretrained(source)
    model = AutoModelForTokenClassification.from_pretrained(
        source, num_labels=len(id2label), id2label=id2label, label2id=label2id
    )
    enc = {n: encode(tok, d, label2id) for n, d in data.items()}

    def metric(p):
        guessed = np.argmax(p.predictions, axis=-1)
        gold, pred = [], []
        for g, q in zip(p.label_ids, guessed, strict=True):
            keep = g != -100
            gold.append([id2label[int(x)] for x in g[keep]])
            pred.append([id2label[int(x)] for x in q[keep]])
        return {"f1": entity_scores(gold, pred)["overall"]["f1"]}

    warmup = int(0.1 * -(-len(data["train"]) // args.batch) * args.epochs)
    kw = dict(output_dir=str(work), per_device_train_batch_size=args.batch,
              per_device_eval_batch_size=64, learning_rate=args.lr, weight_decay=0.01,
              num_train_epochs=args.epochs, warmup_steps=warmup, save_strategy="epoch",
              load_best_model_at_end=True, metric_for_best_model="f1", save_total_limit=1,
              fp16=torch.cuda.is_available(), seed=seed, report_to="none")  # fmt: skip
    try:
        targs = TrainingArguments(eval_strategy="epoch", **kw)
    except TypeError:
        targs = TrainingArguments(evaluation_strategy="epoch", **kw)
    trainer = Trainer(model=model, args=targs, train_dataset=Rows(enc["train"][0]),
                      eval_dataset=Rows(enc["valid"][0]), compute_metrics=metric,
                      data_collator=DataCollatorForTokenClassification(tok))  # fmt: skip
    t0 = time.time()
    trainer.train()
    row = {"model": model_id, "seed": seed, "train_seconds": round(time.time() - t0, 1)}
    for name in ("valid", "test"):
        e, ids = enc[name]
        pred = predict_tags(trainer, e, ids, data[name], id2label)
        row[name] = entity_scores([t for _, t in data[name]], pred)
    row["truncated_sentences"] = sum(
        len({w for w in ids if w is not None}) < len(d[0]) for ids, d in zip(
            enc["test"][1], data["test"], strict=True)
    )  # fmt: skip
    return row, trainer, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--models-dir")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    label2id = json.loads((Path(args.data) / "label.json").read_text("utf-8"))
    id2label = {i: n for n, i in label2id.items()}
    data = {n: read_split(Path(args.data) / f"{f}.json", id2label)
            for n, f in (("train", "train"), ("valid", "valid"), ("test", "test"))}  # fmt: skip
    results, best = [], {}
    for model_id in args.models.split(","):
        for seed in map(int, args.seeds.split(",")):
            work = out / "work"
            row, trainer, tok = run_one(model_id, seed, data, id2label, label2id, args, work)
            results.append(row)
            print(model_id, seed, "valid F1", round(row["valid"]["overall"]["f1"], 4),
                  "test F1", round(row["test"]["overall"]["f1"], 4), flush=True)  # fmt: skip
            if model_id not in best or row["valid"]["overall"]["f1"] > best[model_id][0]:
                keep = out / "candidates" / model_id.split("/")[-1]
                shutil.rmtree(keep, ignore_errors=True)
                trainer.save_model(str(keep))
                tok.save_pretrained(str(keep))
                best[model_id] = (row["valid"]["overall"]["f1"], seed, keep)
            shutil.rmtree(work, ignore_errors=True)
            (out / "results.json").write_text(json.dumps(results, indent=1), "utf-8")
    mean_valid = {
        m: sum(r["valid"]["overall"]["f1"] for r in results if r["model"] == m)
        / sum(r["model"] == m for r in results) for m in best
    }  # fmt: skip
    winner = max(mean_valid, key=mean_valid.get)
    shutil.rmtree(out / "best_model", ignore_errors=True)
    shutil.copytree(best[winner][2], out / "best_model")
    (out / "best.json").write_text(json.dumps({"model": winner, "seed": best[winner][1],
        "mean_valid_f1": mean_valid}, indent=1), "utf-8")  # fmt: skip
    shutil.rmtree(out / "candidates", ignore_errors=True)
    print("best model by mean validation F1:", winner)


if __name__ == "__main__":
    main()
