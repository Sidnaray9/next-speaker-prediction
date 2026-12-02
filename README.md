# Who Speaks Next? Next-Speaker Prediction in Four-Person Meetings

I built a hierarchical BiLSTM that predicts which of four participants speaks next in AMI meetings: 0.712 macro-F1 on unseen meetings. Ablations show that almost all of the signal comes from who has been speaking, not from what they said.

![Test macro-F1 for the full model, ablations and rule baselines](assets/macro_f1.png)

## Why I built this
A voice assistant or meeting agent with several people in the room has to know when it is its turn, and whose turn comes next. Next-speaker prediction from transcripts is a clean way to measure how much of turn-taking is visible in the words and the speaker sequence alone. I built this during my MSc in AI.

## What I did
- **Built turns from word timings.** I parsed the word-level AMI transcripts (986,960 words) and merged consecutive words by one speaker into a turn unless the pause was longer than 0.5 s. I kept the 147 meetings with exactly four speakers (A to D).
- **Framed it as 4-way classification.** The model sees the last 8 turns (text plus speaker), the current turn and the current speaker, and predicts the speaker of the next turn. That gives 196,159 examples.
- **Split by meeting, not by example** (117 / 15 / 15 meetings for train / dev / test). Neighbouring turns from one meeting never appear on both sides of the split.
- **Hierarchical BiLSTM:**
  - a shared word-level BiLSTM encodes each turn;
  - history turns are tagged with a learned speaker embedding;
  - a context BiLSTM reads the 9-turn sequence;
  - the current speaker's embedding joins the context vector before a small MLP (2.0M parameters).
- **Training:**
  - class-weighted cross-entropy, so the least frequent speaker (D) still counts;
  - AdamW at lr 3e-4, gradient clipping;
  - the learning rate halves when dev macro-F1 stalls, and early stopping on dev macro-F1 restores the best epoch.
- **Measured where the signal comes from:**
  - three ablations (no history, no speaker identities, text only);
  - four rule baselines;
  - accuracy slices by transition type, turn length, question-like turns and the number of active speakers.

## Results
Single run (seed 42), test set of 15 unseen meetings, 21,011 examples. Numbers come from the saved outputs of the original run (`results/original_run.json`). `python scripts/run_experiments.py --data-only` reproduces every data count exactly.

| System | Accuracy | Macro-F1 |
|---|---|---|
| **Hierarchical BiLSTM, full** | **0.714** | **0.712** |
| Rule: the previous speaker speaks again (A, B, A) | 0.677 | 0.674 |
| BiLSTM without dialogue history | 0.329 | 0.306 |
| BiLSTM without any speaker identities | 0.260 | 0.250 |
| BiLSTM, current turn text only | 0.260 | 0.250 |
| Random | 0.250 | 0.248 |
| Majority speaker | 0.285 | 0.111 |
| Rule: the current speaker continues | 0.055 | 0.055 |

What the numbers say:
- **Turn-taking structure is the signal.** One rule, "the person who spoke before the current speaker goes next", gets 0.674. Remove speaker identities and the BiLSTM falls to chance, even though it still reads all 9 turns of text. The full model, which also reads the words, adds about 4 points over that rule.
- **Where the model fails:**
  - When the same speaker continues after a pause (about 1 in 20 turns), accuracy is 18%, against 75% when the speaker changes.
  - Accuracy falls with turn length: 77% after 1 to 3 words, 45% after more than 20, because after a long contribution anyone may reply.
  - It also falls as more people join in: 77% with 2 active speakers in the history, 65% with all 4.
- **It overfits fast.** Dev macro-F1 peaked at epoch 2 (0.717), and dev loss rose from there while training loss kept falling.

These are single-run numbers. The 4-point gain over the rule baseline is consistent across speakers (per-speaker F1 0.68 to 0.73), but I have not measured seed variance yet.

## Tech stack
Python, PyTorch, scikit-learn, pandas, NumPy, PyYAML, pytest

## How to run
```bash
git clone https://github.com/Sidnaray9/next-speaker-prediction.git
cd next-speaker-prediction
pip install -r requirements.txt
pytest -q                                            # CPU tests on a synthetic meeting
python scripts/run_experiments.py --data-only        # downloads AMI annotations (~20 MB), builds the dataset
python scripts/run_experiments.py                    # full model + 3 ablations + baselines (GPU recommended)
```
`notebooks/colab_run_experiments.ipynb` runs the same steps on a Colab GPU.

## Project structure
```
src/next_speaker/data.py      AMI download, word parsing, turn building, examples, meeting split, vocabulary
src/next_speaker/model.py     hierarchical BiLSTM with ablation switches
src/next_speaker/train.py     batching, class-weighted training, early stopping, evaluation
src/next_speaker/analysis.py  rule baselines and error slices
scripts/run_experiments.py    end-to-end run
configs/default.yaml          all settings
results/original_run.json     numbers reported above
```

## What I'd do next
- Run 3 to 5 seeds and report mean ± std for the full model and the strongest baseline.
- Mask only the historical words while keeping the speaker sequence, to separate the value of past text from past speakers. My "no history" ablation removes both.
- Add timing features (pause length, overlap) and compare against a small transformer encoder over the same inputs.

## Acknowledgements
Data: [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) manual annotations v1.6.2 (Carletta et al., 2005; University of Edinburgh; CC BY 4.0). Libraries: PyTorch, scikit-learn, pandas, NumPy.

## License
MIT

---
Built by Sid Narayanan · [LinkedIn](https://www.linkedin.com/in/siddharth-narayanan-19b86722a/) · [GitHub](https://github.com/Sidnaray9)
