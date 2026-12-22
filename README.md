# Bayesian prototypes for calibrated few-shot object detection

Code and notebooks for

> Md. Mushfiqul Haque Omi and Md. Rezaul Karim. *How Bayesian prototypes affect calibration in few-shot object detection: a prototype-norm effect, not Bayesian averaging.* Submitted to Royal Society Open Science, 2026.

A Bayesian prototype head reads region features from a frozen detector, models each class as a Gaussian whose spread shrinks as 1/K, and scores each region against sampled prototypes. The paper shows that its calibration gain comes almost entirely from a closed-form shrinkage of the cosine similarity, `kappa = |mu| / sqrt(|mu|^2 + tr Sigma)`, not from averaging over samples. The head is studied on a frozen Faster R-CNN and then attached to three foundation-model few-shot detectors (FSOD-VFM, DE-ViT, Grounding DINO).

| | DOI |
|---|---|
| This code (archived releases) | v1.1.0 (cited in the paper): [10.5281/zenodo.25189561](https://doi.org/10.5281/zenodo.25189561); v1.0.0: [10.5281/zenodo.25100962](https://doi.org/10.5281/zenodo.25100962) |
| Data: per-detection records, trained heads, fitted parameters, reports | version 2 (cited in the paper): [10.5281/zenodo.25191980](https://doi.org/10.5281/zenodo.25191980); version 1: [10.5281/zenodo.25091794](https://doi.org/10.5281/zenodo.25091794) |

## Repository layout

```
notebooks/
  faster_rcnn/          the Faster R-CNN study (main results of the paper)
  foundation_models/    the head on FSOD-VFM, DE-ViT, CD-ViTO and Grounding DINO
  thesis_original/      the first benchmark from the MSc thesis (archived; not used in the paper)
reproduce/              CPU script that recomputes the Faster R-CNN tables and tests from the saved records
paper_figures/          scripts that draw the figures from numbers copied from the reports
tools/                  export of the saved results for the data record (authors only)
data/README.md          layout of the data record
```

## 1. Check the Faster R-CNN tables and tests (CPU, a few minutes)

Every evaluation was saved per detection, so the tables and statistical tests can be recomputed without the detector or the images.

```bash
git clone https://github.com/Mushfiq-99/bayesian-prototype-fsod-calibration
cd bayesian-prototype-fsod-calibration
pip install -r requirements-reproduce.txt

# download fsod_records.zip from the data record (DOI above) and unpack it
unzip fsod_records.zip            # creates FSOD_Q2_outputs/fw_v1 and FSOD_Q2_outputs/pnc_v1

python reproduce/reproduce_report.py --data FSOD_Q2_outputs
```

The script prints one report and saves it, with CSV tables, under `FSOD_Q2_outputs/fw_v1/revision/`. It runs the code of the reporting cells R0, R1, R2-REPORT, R4-REPORT and R6-REPORT of the notebooks and covers calibration by method and K with head-bootstrap intervals, paired comparisons at configuration, training-run and mixed-model level with Holm correction, the penalty decomposition and prototype lengths, the explanation checks, and calibration without the 0.5 score cut-off.

## 2. Re-run the experiments (Colab or any machine with a GPU)

### Data

- **PASCAL VOC 2012 trainval**, from the [official site](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/), under `DATA_ROOT/Dataset/VOC/`. The notebooks search a few folder levels for `Annotations/`, `ImageSets/` and `JPEGImages/`.
- **CD-FSOD targets** (ArTaxOr, NEU-DET, UODD), only for the cross-domain check, from the [CD-FSOD benchmark](https://yuqianfu.com/CDFSOD-benchmark), under `DATA_ROOT/Dataset/CDFSOD/` (archives or extracted).
- **Class index.** The episodes are drawn from a cached per-class index, `DATA_ROOT/voc_cache/voc2012_*_index.pkl`. The Faster R-CNN notebooks build it on the first run; the foundation-model notebooks reuse it, which makes their episodes identical to the Faster R-CNN episodes.
- **Saved results (optional).** Unpack the archives of the data record into `DATA_ROOT`: `fsod_records.zip` and `fsod_heads.zip` for the Faster R-CNN notebooks, `fm_<detector>.zip` for the foundation-model notebooks, and `fsod_revision_r2.zip` (data record version 2) for notebooks 06 and 07: it holds the base-only run's heads, fits, per-episode records and report (`FSOD_Q2_outputs/base_only_v1/`) and the fitted values and tables of the pseudo-novel refit (`.../revision/pnfit/`). The notebooks then load every head, fitted parameter, cached detection and record, and compute only what is missing. With `fm_<detector>.zip` in place, everything after stage A runs on a CPU without the detector (step 3 of each foundation-model notebook's *Run* instructions).

### Paths

Faster R-CNN notebooks: the first code cell (PATHS), or environment variables.

| Variable | Meaning | Colab default |
|---|---|---|
| `FSOD_DATA_ROOT` | folder holding `Dataset/VOC/...`, `voc_cache/` and `FSOD_Q2_outputs/` | `/content/drive/MyDrive` |
| `FSOD_WORK_DIR` | fast scratch space (local VOC link, feature cache) | `/content` |
| `FSOD_VOC_INNER` | VOC 2012 trainval folder inside `FSOD_DATA_ROOT` | `Dataset/VOC/VOC2012_train_val/VOC2012_train_val` |

If `FSOD_DATA_ROOT` does not start with `/content/drive`, Google Drive is not mounted. Foundation-model notebooks: `DATA_ROOT` and `VOC_INNER` in the SETTINGS cell.

### Running

Every notebook is *Run all*-safe: each finished unit is written to disk at once and skipped on the next run, so after a disconnect *Run all* continues where it stopped. Reports are printed between `BEGIN` and `END` lines and saved as text files next to the results.

**Faster R-CNN** (`notebooks/faster_rcnn/`, run in this order)

| Notebook | What it produces | Needs | GPU time (T4) |
|---|---|---|---|
| `01_main_experiments` | five training runs, extensions (FW-1), joint loss (FW-2), cross-domain check (FW-3), pre-specified tests (FW-REPORT), joint-loss ablation and evaluation without the cut-off (ABL) | VOC; CD-FSOD for FW-3 | 8–12 h in total |
| `02_explanations` | saliency maps, support attribution, uncertainty penalty by K, deletion test, explanation figures | 01 | about 20 min |
| `03_baselines_statistics_timing` | other calibration measures and run-level tests (R1); length-corrected and per-K baselines, penalty decomposition, T = 10 / 200 (R2); timing (R3); explanation checks with added baselines (R4) | 01 | about 3 h |
| `04_no_cutoff_evaluation` | every method without the 0.5 cut-off (R6); κ, fitted σ0², F6–F8 | 01, 03 | about 2 h |
| `05_head_level_statistics` | tests with the 15 trained heads as units, mixed models, equal-mass ECE | 03, 04 | CPU, minutes |
| `06_pseudo_novel_refit` | per-shot calibrators refitted on familiar or pseudo-novel fitting episodes only, applied to the saved no-cut-off records (supplement S6) | 01, 03, 04 | about 30 min, then CPU |
| `07_base_only_detector` | the core comparison repeated on TFA's base-only Faster R-CNN detectors (ResNet-101 FPN, detectron2), queries from VOC 2007 test (supplement S7); self-contained | VOC 2012, VOC 2007 test | 2–3 h |

**Foundation models** (`notebooks/foundation_models/`, independent of each other)

| Notebook | Detector | Head input | Stage A (T4) |
|---|---|---|---|
| `FM1_FSOD-VFM` | FSOD-VFM (ICLR 2026), training-free | DINOv2 mask-pooled feature (1024-d) | 5–8 h |
| `FM2_DE-ViT` | DE-ViT (CoRL 2024), released VOC model per split | DINOv2 instance tokens (1024-d) | 3–5 h |
| `FM3_CD-ViTO` | CD-ViTO (ECCV 2024), fine-tuned with its own recipe | DINOv2 instance tokens (1024-d) | 8–10 h |
| `FM4_GroundingDINO` | Grounding DINO base, frozen, text-prompted | decoder output of the box's query (256-d) | 2–3 h |

Each runs a smoke test first (`SMOKE = True`), then stage A on the GPU (the frozen detector's boxes, scores and features), then stage B and the reports on CPU. CD-ViTO is prepared with the same protocol; its results are not in the paper. The DE-ViT and CD-ViTO checkpoints must be downloaded by hand from the authors' Rutgers Box folder; the notebook header lists the files. Outputs go to `DATA_ROOT/FSOD_FM_calibration/<detector>/`.

### Where each result comes from

| Paper section | Notebook (cell) |
|---|---|
| Results (a): main results at a glance (table 3) | all of the below |
| Results (b)(i): fitted parameters | faster_rcnn/01 (FW-1, FW-2); 04 (R6-REPORT D) |
| (b)(ii) Main results: calibration above the score cut-off | 01 (FW-1, FW-2); 03 (R1, R2); 05 |
| (b)(iii) Main results: every box scored | 04 (R6, R6-REPORT A–B); 01 (ABL-2) |
| (b)(iv) Ablation: where the gain comes from | 03 (R2, R2-REPORT); 04 (R6-REPORT C) |
| (b)(v) Case study: confidence that follows the support set | 01 (FW-REPORT, F8); 04 (R6-REPORT E); 06 (PNF-4) |
| (b)(vi) Ablation: extensions that did not help | 01 (FW-REPORT, FW-ALL) |
| (b)(vii) Ablation: the joint calibration and ranking loss | 01 (FW-2, ABL, ABL-REPORT) |
| (b)(viii) Robustness: a detector never trained to detect the novel classes | 07 (BO-9) |
| (b)(ix) Robustness: other domains | 01 (FW-3, FW-REPORT); 04 (R6-REPORT F) |
| (b)(x) Explanations | 02; 03 (R4) |
| Experimental setup (e): settings and implementation (wall-clock time) | 03 (R3) |
| Results (c): foundation-model detectors, all parts | FM1, FM2, FM4 (REPORT, SUPPLEMENT, MATCHED, FURTHER EXPERIMENTS) |

## Notes

- The detector uses torchvision's `FasterRCNN_ResNet50_FPN_Weights.COCO_V1`, pre-trained on COCO, which contains all twenty VOC classes. The novel classes are novel to the trained head, not to the frozen backbone. Grounding DINO was also pre-trained on data containing the VOC classes.
- Output folder names (`FSOD_Q2_outputs/fw_v1`, `fw_v1/revision`, `review/`) are kept as they were when the results were produced, so the notebooks find the archived results.

## Environment

- `requirements.txt`: full notebooks.
- `requirements-reproduce.txt`: the CPU reproduction only.

The results were produced on Google Colab (Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, CUDA 13.0, NVIDIA Tesla T4; foundation-model runs also on L4). The full package list of that runtime is in `environment_colab.txt` in the data record. The foundation-model notebooks install their detectors from the authors' repositories at fixed commits.

## Licence

- **Code:** MIT, see [`LICENSE`](LICENSE).
- **Data record** (records, trained heads, reports): CC BY 4.0, see [`LICENSE-DATA.md`](LICENSE-DATA.md).

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite the paper and the code release.

## Use of AI tools

Parts of the analysis code, the notebook infrastructure and this repository's scripts were written with the help of an AI assistant (Claude, Anthropic). The authors checked the code and every reported number.
