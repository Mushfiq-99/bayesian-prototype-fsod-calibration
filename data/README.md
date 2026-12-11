# Data record layout

The saved results are not in this repository; they are in the Zenodo data record (DOI in the main README).
The record holds these files, built by `tools/export_data_for_zenodo.ipynb`:

| File | Contents |
|---|---|
| `fsod_records.zip` | Faster R-CNN records, progress files, fitted parameters, explanation records, reports |
| `fsod_heads.zip` | Faster R-CNN trained heads |
| `fm_FSOD-VFM.zip`, `fm_DE-ViT.zip`, `fm_GroundingDINO.zip` | foundation-model results, one archive per detector |
| `MANIFEST.csv` | path, size and SHA-256 of every file inside every archive |
| `ARCHIVES.csv` | size, MD5 and SHA-256 of each archive |
| `environment_colab.txt` | package versions of the runtime |

Unpack every archive into one folder (`DATA_ROOT`). The PASCAL VOC and CD-FSOD images are not in the record; download them from their original sources (main README).

## Faster R-CNN (`fsod_records.zip`, `fsod_heads.zip`)

```
FSOD_Q2_outputs/
  fw_v1/                       Faster R-CNN results: notebook 01, and 03 and 04 under revision/
    fw_progress.pkl            FW-1: standard heads, five runs; maps (split, K, seed) -> unit file, plus nAP50 per method
    fw_joint_progress.pkl      FW-2: joint-loss heads
    fw_cd_progress.pkl         FW-3: cross-domain check
    units/                     one pickle per (group, K, seed): per-detection arrays for every method
                               (score, correct, iou, unc_entropy, unc_var, K, ...)
    ablation/                  ABL-1 (joint-loss terms, lambda_cal sweep) and ABL-2 (no score cut-off)
    fits/                      fitted variance floor sigma0^2, temperatures and extension parameters per head (JSON)
    heads/                     joint-loss and ablation heads (*.pt, in fsod_heads.zip)
    bank/                      support-feature bank of the training classes (for the domain distance)
    xai/                       explanation records (notebook 02)
    report/, fw_report_*.txt   the reports printed by notebook 01
    revision/                  notebooks 03 and 04
      units/                   r2_* (cut-off 0.5) and r6_* (no cut-off) per-detection records, with per-episode lengths
      fits/                    per-K similarity scale and per-K Platt parameters (JSON)
      xai/                     explanation records with the added baselines (two training runs)
      r2_progress.pkl, r6_progress.pkl, r3_timing.json
      report/                  reports of notebooks 03, 04 and 05
  pnc_v1/                      standard heads (pseudo-novel protocol) and their progress file
    heads/                     *.pt (in fsod_heads.zip)
  *.txt, *.csv, *.json         reports and tables of the original thesis runs (notebooks/thesis_original)
```

`MANIFEST.csv` lists every file with its size and SHA-256. The pickles hold plain Python and NumPy objects; load
them with `pickle.load`. A head file is a PyTorch `state_dict` for the head defined in Cell 6 of the Faster R-CNN notebooks.

## Foundation models (`fm_<detector>.zip`)

Each archive unpacks to `FSOD_FM_calibration/<detector>/`, the folder the notebook writes to. With it in place under `DATA_ROOT` (and VOC 2012 in place as for a full run), run the cells listed in step 3 of the notebook's *Run* instructions instead of *Run all*: stage A is then not needed, so neither the detector, its weights nor a GPU is. Stage B, the reports and the further experiments load what is saved and compute only what is missing.

```
cache/pool/, cache/train/     region features of support boxes and training images (head training)
cache/<kind>/                 stage A: the detector's boxes, scores and features per (split, K, seed), fitting and evaluation
heads/                        trained heads, one per (split, seed, loss)
units/                        stage B: every method's confidence per (split, K, seed)
progress.pkl                  index of finished units and fitted parameters
review/                       further experiments (CORE-8): extra heads, per-run results, CSV tables
report_*.txt                  reports
```
