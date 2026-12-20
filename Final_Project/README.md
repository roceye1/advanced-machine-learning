# Accuracy per GPU-Hour: Automated Tuning and Early Stopping for Galaxy Morphology Classification

Aamir Sohaib, Advanced Machine Learning final project, December 2026.

[Read the final report (PDF)](report/Galaxy%20Morphology%20Final%20Report%20-%20Aamir%20Sohaib.pdf)

## Summary

I compared random search, tree-structured Parzen estimator (TPE), and Hyperband using Optuna under an equal 72-epoch search budget. I also measured the training time saved and accuracy lost with Keras early stopping. I used Galaxy10 DECaLS, an ImageNet-pretrained EfficientNetB0, and three random seeds. The experiments ran on two NVIDIA T4 GPUs on Kaggle and used about 5.5 GPU-hours.

## Key results

- I removed 59 pairs of identical images with conflicting labels (118 images), leaving 17,618 images. I used a 70/15/15 split (12,332 / 2,643 / 2,643).
- The mean test macro-F1 after 10 epochs across three seeds was 0.546 for the small CNN, 0.759 for default EfficientNet, 0.773 for random search, 0.776 for TPE, and 0.776 for Hyperband. All three search methods improved on the default by about 0.015. The seed-to-seed spread was larger than the differences among methods.
- Training default EfficientNet for 30 epochs reached 0.792, exceeding every tuned model while using less GPU time.
- Early stopping with patience 2-3 saved 52%-60% of training time for a 0.023-0.028 macro-F1 loss. Patience 5 with validation macro-F1 monitoring lost no macro-F1 and saved only 6% of training time.

![Figure 2. Test macro-F1 across models and search methods](figures/Figure%202%20-%20test.png)

![Figure 4. Early stopping time and macro-F1 trade-off](figures/Figure%204%20-%20stopping.png)

## Repository structure

```text
Final_Project/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── report/
│   ├── Galaxy Morphology Final Report - Aamir Sohaib.pdf
│   └── Galaxy Morphology Final Report - Aamir Sohaib.docx
├── notebooks/
│   ├── galaxy-pilot.ipynb
│   └── galaxy-main-study.ipynb
├── scripts/
│   └── make_charts.py
├── results/
│   ├── test_results.csv
│   ├── search_results.csv
│   ├── early_stopping_results.csv
│   ├── per_class_recall.csv
│   └── label_conflicts.csv
└── figures/
    ├── Figure 1 - conflicts.jpg
    ├── Figure 2 - test.png
    ├── Figure 3 - search.png
    ├── Figure 4 - stopping.png
    ├── Figure 5 - confusion.jpg
    ├── Figure 6 - recall.png
    ├── Figure 7 - disagreements.jpg
    └── Figure 8 - gradcam.jpg
```

- `report/` contains the final report in PDF and Word formats.
- `notebooks/` contains the timing pilot and main experiment notebooks.
- `scripts/` contains the chart-generation script.
- `results/` contains the CSV results used in the report.
- `figures/` contains all eight report figures.

## How to reproduce

1. Open [galaxy-pilot.ipynb](notebooks/galaxy-pilot.ipynb) and [galaxy-main-study.ipynb](notebooks/galaxy-main-study.ipynb) in Kaggle. Select the GPU T4 x2 accelerator and enable internet access.
2. Run the pilot notebook first to check training time per epoch.
3. Run the main study notebook, which takes about 2.8 hours. It downloads Galaxy10 DECaLS from Zenodo (DOI 10.5281/zenodo.10845026) and verifies its SHA-256 hash. I used TensorFlow 2.21 and Keras 3.13 on Kaggle.
4. To redraw Figures 2, 3, 4 and 6 locally, run these commands from the `Final_Project/` folder:

```bash
python -m pip install -r requirements.txt
python scripts/make_charts.py
```

The script writes `fig_test.png`, `fig_search.png`, `fig_stopping.png` and `fig_recall.png` in the current directory.

## Results files

| CSV file | Report item |
| --- | --- |
| [test_results.csv](results/test_results.csv) | Table 5, Figure 2 |
| [search_results.csv](results/search_results.csv) | Figure 3 |
| [early_stopping_results.csv](results/early_stopping_results.csv) | Table 7, Figure 4 |
| [per_class_recall.csv](results/per_class_recall.csv) | Figure 6 |
| [label_conflicts.csv](results/label_conflicts.csv) | Table 2, Figure 1 |

Test scores are means across three seeds. The confidence intervals use 2,000 bootstrap samples of the 2,643 test images.

## Data credit

I used Galaxy10 DECaLS (Leung & Bovy, 2024), with volunteer labels from Galaxy Zoo and images from the DESI Legacy Imaging Surveys. The dataset is downloaded by the notebooks.

## License

This project's code is licensed under the [MIT License](LICENSE).
