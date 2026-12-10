# Licence for the data record

The files deposited in the Zenodo data record for this project are released under the
**Creative Commons Attribution 4.0 International licence (CC BY 4.0)**: https://creativecommons.org/licenses/by/4.0/
This covers `fsod_records.zip` (per-detection records, progress files, fitted parameters, explanation records and
reports), `fsod_heads.zip` (trained head weights), `MANIFEST.csv` and `environment_colab.txt`.

You may share and adapt them for any purpose, provided you give appropriate credit (cite the paper and the data
record), link to the licence and indicate if changes were made.

Third-party material is not included and keeps its own terms:
- **PASCAL VOC 2012** images and annotations: see http://host.robots.ox.ac.uk/pascal/VOC/ (Flickr terms of use).
- **CD-FSOD targets** (ArTaxOr, NEU-DET, UODD): see each dataset's own licence via https://yuqianfu.com/CDFSOD-benchmark.
- **torchvision Faster R-CNN weights** (`FasterRCNN_ResNet50_FPN_Weights.COCO_V1`): BSD-3-Clause (torchvision), trained on MS COCO.

The trained heads were trained on top of those frozen weights; the heads themselves are our work and are covered by CC BY 4.0.
The code in this repository is covered by the MIT licence in `LICENSE`.
