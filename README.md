# Asymmetric Memory Allocation

> **Asymmetric Memory Allocation for Storage-Efficient Training-Free First-Shot Anomalous Sound Detection**\
> Sujin Choi, Sungjin Yang, Yongwoo Shin\
> Korea Electronics Technology Institute (KETI) · *Sensors* **2027**, 27(1), 12\
> [Paper](https://www.mdpi.com/1424-8220/27/1/12) · [PDF](https://www.mdpi.com/1424-8220/27/1/12/pdf) · [DOI](https://doi.org/10.3390/s0004749467) · [`paper/`](paper)

[![Paper](https://img.shields.io/badge/Sensors-2027%2C%2027(1)%2C%2012-orange)](https://www.mdpi.com/1424-8220/27/1/12)
[![Task](https://img.shields.io/badge/DCASE%202025-Task%202-4b8bbe)](https://dcase.community/challenge2025/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#installation--usage)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Asymmetric memory allocation builds the nearest-neighbor memory of a frozen audio encoder from every target normal clip and a quarter of the source normal clips, selected by greedy farthest-point coreset selection. On a new machine type it needs no encoder updates, no anomaly labels and no test-time domain labels. Domain labels are used only for the normal clips at enrollment. With frozen BEATs features on the DCASE 2025 Task 2 evaluation set, it reaches an official score of **61.4%** against 56.7% for a global memory of all normal clips while storing 74.2% fewer feature values.

<p align="center">
  <img src="assets/framework.png" width="700"/>
</p>

## Highlights

- **Asymmetric memory** — all target normals are kept, and the source normals are reduced to a quarter by a coreset that starts from the source clip closest to the target normals.
- **Grouped retrieval** — the eight frequency components of the encoder output form four groups, each with its own memory, and the anomaly score averages the two largest group-wise 1-NN cosine distances.
- **Nine-cell average** — over three frozen encoders and the DCASE 2023 to 2025 evaluation sets, the backend averages 61.1% against 58.6% for the global full memory.
- **Deterministic** — given the frozen features, every step of enrollment and scoring is deterministic.

## Results

Official score Ω (%) of BEATs-iter3 layer 12 on DCASE 2025 Task 2. Ω is the harmonic mean of source AUC, target AUC and pAUC over the machine types. Stored values are relative to the global full memory.

| Memory | Grouped retrieval | Stored values | Ω dev | Ω eval |
|---|:---:|---:|---:|---:|
| Global full memory (control) | | 100% | 62.7 | 56.7 |
| Grouped full memory | ✓ | 100% | 61.6 | 57.9 |
| Global asymmetric memory | | 25.8% | 64.1 | 59.5 |
| **Asymmetric memory allocation (this repository)** | ✓ | **25.8%** | 62.8 | **61.4** |

Comparisons with published systems, score-level calibration and local density normalization are in Table 7 and Section 5 of the paper.

## Installation & Usage

```bash
git clone https://github.com/sujin-1013/asymmetric-memory-allocation.git
cd asymmetric-memory-allocation
pip install -r requirements.txt
```

Three inputs are not redistributed here. Download the DCASE 2025 Task 2 data from the [challenge page](https://dcase.community/challenge2025/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) and arrange it as `<data_root>/{dev_data,eval_data}/raw/<machine>/{train,test}/*.wav`. The evaluation ground truth `eval_data_list_2025.csv` comes from the [official evaluator](https://github.com/nttcslab/dcase2025_task2_evaluator), and `BEATs_iter3.pt` from the [BEATs release](https://github.com/microsoft/unilm/tree/master/beats).

```bash
# 1. Frozen BEATs features, first 10 s of each clip, max pooled over time (GPU recommended)
for split in dev eval; do
  python scripts/extract_features.py --data-root <data_root> --checkpoint BEATs_iter3.pt \
      --split $split --out caches/beats
done

# 2. Anomaly scores and the official score (CPU, a few seconds)
python scripts/run_scoring.py --cache caches/beats --eval-list eval_data_list_2025.csv --out results
```

The scorer writes one `anomaly_score_<split>_<machine>.csv` per machine type and `metrics.json`, and prints the official score of each split. On our machine it printed 61.4% on the evaluation set and 62.7% on the development set. The paper's development value of 62.750 lies on the rounding boundary, and the run gave 62.749. The settings are r = 0.25, four groups of two components and K = 2, as in `amr/constants.py`.

## Repository structure

```
asymmetric-memory-allocation/
├── amr/
│   ├── constants.py          # machine types and the method's settings (r = 0.25, K = 2)
│   ├── features.py           # frozen BEATs features, first 10 s, max pooled over time
│   ├── memory.py             # anchored greedy farthest-point source coreset + all target normals
│   ├── scoring.py            # grouped 1-NN cosine distance, top-K aggregation
│   ├── data.py               # feature cache and label loading
│   └── metrics.py            # official DCASE Task 2 score
├── scripts/
│   ├── extract_features.py   # audio -> feature cache
│   └── run_scoring.py        # feature cache -> scores and metrics.json
├── beats/                    # Microsoft BEATs model code (MIT), unmodified
├── assets/framework.png      # overview figure (Figure 1 of the paper)
├── paper/                    # published paper (Sensors 2027, 27(1), 12)
├── requirements.txt
└── LICENSE
```

## Citation

```bibtex
@article{choi2027asymmetric,
  title   = {Asymmetric Memory Allocation for Storage-Efficient Training-Free First-Shot Anomalous Sound Detection},
  author  = {Choi, Sujin and Yang, Sungjin and Shin, Yongwoo},
  journal = {Sensors},
  year    = {2027},
  volume  = {27},
  number  = {1},
  pages   = {12},
  doi     = {10.3390/s0004749467}
}
```

Please also cite the DCASE 2025 Task 2 description (Nishida et al.), ToyADMOS2 (Harada et al.), MIMII DG (Dohi et al.), ToyADMOS2025 (Harada et al.) and BEATs (Chen et al.).

## License & contact

Released under the [MIT License](LICENSE). `beats/` is the Microsoft BEATs implementation under its own [MIT license](beats/LICENSE), from [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beats). The paper is open access under CC BY. The DCASE 2025 Task 2 data is not redistributed here. ToyADMOS2 is licensed CC BY 4.0 and MIMII DG CC BY-NC-SA 4.0.

Sujin Choi — Korea Electronics Technology Institute (KETI) · [@sujin-1013](https://github.com/sujin-1013)
