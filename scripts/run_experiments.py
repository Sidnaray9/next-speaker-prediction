"""Full model, ablations, baselines and error slices on AMI.

    python scripts/run_experiments.py                 # everything (GPU recommended)
    python scripts/run_experiments.py --data-only     # just build and describe the dataset
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from next_speaker import analysis, data, train  # noqa: E402

ABLATIONS = {
    "full model": dict(use_history=True, use_history_speaker=True, use_current_speaker=True),
    "no dialogue history": dict(use_history=False, use_history_speaker=False, use_current_speaker=True),
    "no speaker identities": dict(use_history=True, use_history_speaker=False, use_current_speaker=False),
    "current utterance text only": dict(use_history=False, use_history_speaker=False, use_current_speaker=False),
}


def build(cfg):
    words = data.read_words(data.download(ROOT / cfg["data_dir"]))
    turns = data.build_turns(words, cfg["max_gap"])
    turns4 = data.four_speaker_meetings(turns)
    ex = data.build_examples(turns4, cfg["history"])
    splits = data.split_by_meeting(ex, cfg["seed"])
    facts = {"words": len(words), "turns": len(turns), "four_speaker_turns": len(turns4),
             "meetings": int(turns4["meeting"].nunique()), "examples": len(ex),
             **{f"{k}_examples": len(v) for k, v in splits.items()},
             **{f"{k}_meetings": int(v["meeting"].nunique()) for k, v in splits.items()},
             "test_same_speaker_share": round(float((splits["test"]["speaker"] == splits["test"]["next_speaker"]).mean()), 4)}
    return splits, facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--data-only", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    splits, facts = build(cfg)
    print(json.dumps(facts, indent=2))
    if a.data_only:
        (out / "data_facts.json").write_text(json.dumps(facts, indent=2) + "\n")
        return

    vocab = data.Vocab(splits["train"], cfg["min_word_count"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dl = train.loader(splits["test"], vocab, cfg["batch_size"], False)
    results = {"data": facts, "vocab_size": len(vocab), "ablations": {}}
    for name, flags in ABLATIONS.items():
        c = dict(cfg)
        if name != "full model":
            c.update(max_epochs=cfg["ablation_max_epochs"], patience=cfg["ablation_patience"])
        print(f"\n=== {name} ===")
        model, loss_fn, hist, best_epoch = train.fit(splits, vocab, c, flags, device)
        res = train.evaluate(model, test_dl, device, loss_fn)
        results["ablations"][name] = {k: round(float(res[k]), 4) for k in
                                      ["accuracy", "macro_precision", "macro_recall", "macro_f1"]}
        results["ablations"][name]["best_epoch"] = best_epoch
        hist.to_csv(out / f"training_{name.replace(' ', '_')}.csv", index=False)
        if name == "full model":
            results["error_slices"] = analysis.slices(splits["test"], res["predictions"], res["probabilities"])
    results["baselines"] = analysis.baselines(splits["train"], splits["test"], cfg["seed"]).round(4) \
        .to_dict(orient="records")
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
