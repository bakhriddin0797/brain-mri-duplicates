# Mirrored and rotated duplicates in brain tumor MRI classification

Code, split assignments and model outputs for the manuscript "Effects of Duplicate Images on the Reliability of Automated Brain Tumor Detection and Classification from MRI Images".

Terms: orientation-fixed split = standard split; transformation-aware split = extended split.

- `01_random_and_orientation_fixed_splits.ipynb`: MD5 screening, orientation-fixed grouping, random and orientation-fixed splits, training.
- `02_transformation_aware_experiment.ipynb`: grouping with mirroring and rotation, training on the resulting split, screening and inference on external datasets.
- `split_assignments.csv`: file, label (0 glioma, 1 meningioma, 2 no tumor, 3 pituitary), duplicate groups and partition (0 training, 1 validation, 2 test).
- `predictions/`: validation and test logits per model and seed; logits for the external datasets.
- `analysis/patient_links.py`: checks of the duplicate links and analysis by patient (Sections 4.1-4.3 and 4.6, Table 7). Runs as it is: `python analysis/patient_links.py`.
- `data/duplicate_links.npz`: linked image pairs (i, j, NCC, angle, flip); i and j are row numbers of `split_assignments.csv`, starting at 0.
- `data/patient_codes_duong_et_al.csv`: patient and slice codes from https://github.com/linhduongtuan/brain-tumor-qml (MIT License, see `data/LICENSE_duong_et_al.txt`).
- `figures/`: editable Excel versions of figures and tables, and the Kaggle code for Figure 2.
- `analysis/` (other files): scripts for statistics, tables and figures. Their paths point to the original workspace and must be adapted.

Images are not included. Sources:
- Brain Tumor MRI Dataset: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- BDNeuro-MRI v9: https://doi.org/10.17632/zwr4ntf94j.9
- Brain MRI Images (Tumor and No Tumor): https://doi.org/10.17632/h5gjxxfmrs.1

Environment: Python 3.13, PyTorch 2.11.0, timm 1.0.30, two NVIDIA T4 GPUs (Kaggle).
