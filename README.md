# TamLite-KD

Code, attacked test sets and results for the paper:

> **TamLite-KD: Lightweight and Obfuscation-Robust Code-Mixed Tamil–English Cyberbullying Detection via Clean-to-Noisy Knowledge Distillation**
> Sathea Sree S. and L. Nalini Joseph. *(Journal and DOI to be added on publication.)*

TamLite-KD is a 2.5 M-parameter character-and-word student (10.1 MB, 4.9 MB after INT8) distilled from a MuRIL + XLM-R ensemble. During training it sees clean comments paired with obfuscated copies (leetspeak, look-alike characters, spacing and more), and it learns to give the teachers' *clean-input* prediction for the obfuscated copy.

## Main results (binary offensive vs. not offensive, macro-F1)

| Model | Size (MB) | Clean | Seen attacks, high | Unseen attacks, high |
|---|---|---|---|---|
| **TamLite-KD** (3 seeds) | 10.1 | 0.771 | 0.753 | 0.746 |
| Teacher ensemble (MuRIL + XLM-R) | 2,062.6 | 0.790 | 0.737 | 0.759 |
| MuRIL-base | 950.3 | 0.781 | 0.718 | 0.745 |
| Char TF-IDF + SVM + AUG | 1.1 | 0.777 | 0.753 | 0.759 |

Full tables are in [`results/`](results/) and [`results/SUMMARY.md`](results/SUMMARY.md).

## Repository contents

| Path | What it is |
|---|---|
| `tamlite_kd.py` | The whole pipeline: data, 12 obfuscation attacks, baselines, teachers, TamLite-KD, ablations, statistics, tables and figures |
| `TamLite_KD_Experiments.ipynb` | Google Colab notebook that runs the script on a free T4 GPU |
| `data/attacked_test_sets.csv.gz` | The 4,216 test comments, clean and under every attack condition, as used in the paper |
| `model/tamlite_kd_seed42.pt` | Trained TamLite-KD weights (seed 42, PyTorch `state_dict`) |
| `results/` | Result tables (CSV), LaTeX-ready numbers in `SUMMARY.md`, and figures |

## How to reproduce

**Google Colab (recommended):** open `TamLite_KD_Experiments.ipynb` in Colab, set *Runtime → Change runtime type → T4 GPU*, and choose *Runtime → Run all*. The full run takes about 1.5–2 hours. Finished parts are cached, so a disconnected run can be resumed.

**Locally:**

```bash
pip install -r requirements.txt
python tamlite_kd.py --smoke --out smoke_test   # 2–4 minute check on synthetic data
python tamlite_kd.py --task binary --out results_v2
```

The data are downloaded automatically from Hugging Face (`community-datasets/offenseval_dravidian`, Tamil). The script uses the official validation set as the test set, because the public release has no labelled test set.

**Using the saved model:** the character vocabulary is rebuilt deterministically from the training data, so load the weights after running the data-preparation step of `tamlite_kd.py` (same settings as `results/config.json`).

## Data and licence

- Code: MIT licence (see `LICENSE`).
- The comments come from the DravidianLangTech / DravidianCodeMix Tamil–English corpus (Chakravarthi et al., 2021, 2022), released under CC BY 4.0. `data/attacked_test_sets.csv.gz` is a derived version of its validation split and is shared under the same licence, with attribution to the original authors.
- The data contain offensive language. They are provided for research on detecting such content.

## Citation

If you use this code or the attacked test sets, please cite the paper (reference to be added on publication).
