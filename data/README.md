# Data

The code uses the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) manual annotations, version 1.6.2 (CC BY 4.0). Only the word-level transcripts (`*.words.xml`) are used; no audio or video.

`python scripts/run_experiments.py --data-only` downloads
https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip
into `data/ami/` (git-ignored), then builds the dataset:

| Step | Count |
|---|---|
| Words | 986,960 |
| Turns (same speaker, pause up to 0.5 s) | 212,312 |
| Turns in four-speaker meetings | 197,482 (147 meetings) |
| Examples (8 turns of history) | 196,159 |
| Train / dev / test | 159,928 / 15,220 / 21,011 (117 / 15 / 15 meetings) |
