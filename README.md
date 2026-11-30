# Reading Order Beyond Matched Permutations

Evaluation scripts and prediction pointers for the article
"Reading Order Beyond Matched Permutations: Ordering and Continuity on Document Parsing Benchmarks".

## Contents

| File | What it is |
|---|---|
| `scripts/run_uniform_t05_experiment.py` | Page-level evaluation on OmniDocBench: one-to-one Hungarian matching on normalised edit distance with the similarity cutoff 0.5, then Kendall-tau on the matched blocks and baseline wEPR (K = 3). Also writes the sweeps over K and over the cutoff, and the same scores under a character-trigram TF-IDF matching. |
| `scripts/run_matching_sensitivity.py` | The functions the script above imports: block splitting, ground-truth loader, similarity matrices, `compute_tau`, `compute_wEPR`. |
| `scripts/omni_pilot_paths.example.json` | Template of the local path file that both scripts read. |
| `prediction_pointers.csv` | Frozen prediction pointers for the reported parser runs: for every scored page, the benchmark, the parser, the page id, and the size in bytes and SHA-256 of the prediction Markdown file. |

## The two scores

Both scores are computed on the ground-truth blocks that the matching pairs with a predicted block.

- `compute_tau`: Kendall-tau between the ground-truth order and the predicted order of the matched blocks.
- `compute_wEPR`: for every matched block and each of its next K matched neighbours in ground-truth order, the pair counts as preserved when the two predicted positions differ by at most K, positions being counted over all predicted blocks, matched or not. The score is the share of preserved pairs.

Definitions and notation are in Section 3 of the article.

## Running the evaluation

Requirements: Python 3.9 or later, `numpy`, `scipy`; `rapidfuzz` is used for the edit distance when it is installed.

1. Copy `scripts/omni_pilot_paths.example.json` to `scripts/omni_pilot_paths.local.json` and fill in the path of the OmniDocBench annotation file and of the folders that hold the parser outputs (one Markdown file per page; for MinerU one sub-folder per page).
2. `run_uniform_t05_experiment.py` takes the list of pages to score from three files under `result/` whose names are given in its `main()`. Each is a JSON object of the form `{"pages": [{"page_id": "..."}]}`; the page ids of `prediction_pointers.csv` can be used.
3. Run `python scripts/run_uniform_t05_experiment.py`. It writes one `result/uniform_t05_<parser>_metrics.json` per parser and a summary over the pages shared by all three.

## Prediction pointers

`prediction_pointers.csv` has 25,858 rows.

| Benchmark | Parser | Pages |
|---|---|---|
| OmniDocBench | upstage | 1,621 |
| OmniDocBench | mineru | 1,621 |
| OmniDocBench | paddle | 1,623 |
| Comp-HRDoc | upstage | 7,002 |
| Comp-HRDoc | mineru | 6,996 |
| Comp-HRDoc | paddle | 6,995 |

The parser outputs themselves are not redistributed. The benchmarks are available from their authors: OmniDocBench (https://github.com/opendatalab/OmniDocBench) and Comp-HRDoc (https://github.com/microsoft/CompHRDoc).
