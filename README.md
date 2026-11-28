# Underwater Acoustic Target Recognition (UATR) — ShipsEar PyTorch Pipeline

End-to-end, deterministic (`SEED = 42`) PyTorch and Librosa reproduction of underwater acoustic vessel classification on the **ShipsEar** hydrophone benchmark, evaluating time-frequency representations (**STFT**, **Log-Mel FBank**, **MFCC**) and deep convolutional baselines (**2-Layer CNN** vs. **Modified ResNet18**) against [Li et al., *Journal of Marine Science and Engineering* (2022)](https://doi.org/10.3390/jmse10101428).

> **Project Scope:** This repository covers **Phase 1**—raw hydrophone segmentation, dual random/chronological leakage-free splitting, spectral feature benchmarking (Table 2), and convolutional baseline evaluation (Table 4). Full technical analysis is available in [`report/UATR_ShipsEar_Technical_Report.pdf`](report/UATR_ShipsEar_Technical_Report.pdf).

---

## Key Highlights & Engineering Decisions

* **Zero Future-to-Past Temporal Leakage (Dataset B):** Evaluates every feature and architecture across both **Dataset A** (random 7 : 1.5 : 1.5 clip split; 1,614 / 346 / 343) and **Dataset B** (chronological recording-level split—earliest 70% of each recording to Train, remaining 30% interleaved 1:1 into Val/Test; 1,611 / 346 / 346), quantifying an **11.3%–13.8%** generalization gap hidden by random clip splitting.
* **True Physical SPL Preservation (`ref=1.0`):** Computes Log-Mel FBank energies via `librosa.power_to_db(S_mel, ref=1.0)` rather than per-clip peak normalization (`ref=np.max`), preserving real acoustic energy separation between motorized vessels and quiet ocean ambient noise (**100.0% Class E recall / 0.9600 F1** on Dataset B).
* **Preventing Spatial Collapse in MFCC (`n_mfcc=40`):** Expands MFCC extraction from 20 to **40 cepstral coefficients** so feature height survives ResNet18's five stride-2 downsampling blocks, matching the published Dataset B benchmark exactly (**85.5%**, `0.0%` diff).
* **Stabilizing Shallow CNN Under Chronological Shift (+33.2%):** Adds `AdaptiveAvgPool2d((4, 8))`, leak-free training-set z-score standardization, online **SpecAugment** (up to 10% time/frequency masking), label smoothing (`0.05`), L2 weight decay (`5e-4`), and `CosineAnnealingLR` to lift the 2-layer CNN from **39.9% → 73.1%** on Dataset B.
* **Zero-Retraining Reproducibility:** Serializes trained checkpoints into compressed `.npz` weight packages alongside per-layer audits (`*_layer_weights.csv`) and full 100-epoch histories (`*_epoch_history.csv`), verifying exact test metrics in **0 epochs** when `force_retrain=False`.

---

## Benchmark Results

### 1. Spectral Feature Evaluation on Modified ResNet18 (Paper Table 2 Reproduction)

| Feature Representation | Tensor Shape | Paper A (%) | Ours A (%) | Diff A | Paper B (%) | Ours B (%) | Diff B |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **STFT** (Linear Magnitude, 254 FFT) | `[1, 128, 500]` | 76.9% | **91.5%** | +14.6% | 60.1% | **79.8%** | +19.7% |
| **FBank** (128 Log-Mel, `ref=1.0`) | `[1, 128, 500]` | 93.8% | **98.5%** | +4.7% | 88.2% | **84.7%** | -3.5% |
| **MFCC** (40 Cepstral Coeffs) | `[1, 40, 500]` | 93.8% | **96.8%** | +3.0% | 85.5% | **85.5%** | **0.0%** |

### 2. Baseline Model Comparison on FBank (Paper Table 4 Reproduction)

| Model (FBank) | Trainable Params | Dataset | Paper Acc (%) | Ours Acc (%) | Diff | Macro-Precision | Macro-Recall | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN (2-Layer)** | 1,460,485 | Dataset A | 84.0% | **86.0%** | +2.0% | 0.8739 | 0.8640 | 0.8689 |
| **Baseline CNN (2-Layer)** | 1,460,485 | Dataset B | 39.9% | **73.1%** | +33.2% | 0.7464 | 0.7254 | 0.7357 |
| **Modified ResNet18** | 11,172,805 | Dataset A | 93.7% | **98.5%** | +4.8% | 0.9882 | 0.9875 | **0.9878** |
| **Modified ResNet18** | 11,172,805 | Dataset B | 88.1% | **84.7%** | -3.4% | 0.8679 | 0.8447 | **0.8561** |

*Modified ResNet18 outperforms the 2-layer CNN baseline by **+12.5%** on Dataset A and **+11.6%** on Dataset B.*

---

## Visual Proof & Error Analysis

### Sample Extracted Spectrograms (5s Clip — Class C Passenger Ferry)

| Linear STFT (`128 × 500`) | Log-Mel FBank (`128 × 500`) | MFCC (`40 × 500`) |
| :---: | :---: | :---: |
| ![STFT](assets/sample_spectrograms/sample_0000_STFT.png) | ![FBank](assets/sample_spectrograms/sample_0000_FBank.png) | ![MFCC](assets/sample_spectrograms/sample_0000_MFCC.png) |

### Test-Set Confusion Matrices (FBank)

![Confusion Matrices](assets/Baselines_Confusion_Matrices.png)

*Primary chronological error mode:* On Dataset B, 20/73 Class D clips (ocean liners / Ro-Ro cargo) are misclassified as Class C (passenger ferries) due to overlapping low-frequency diesel propulsion and hull-cavitation harmonics under shifting vessel range.

### 100-Epoch Training & Validation Curves

![Training and Validation Curves](assets/Baselines_Train_Val_Curves.png)

---

## Dataset & Preprocessing Summary

The **ShipsEar** dataset (Santos-Domínguez et al., 2016) contains **90 hydrophone recordings** (52,734 Hz native sample rate) spanning 11 vessel categories and ambient marine noise. Raw `.wav` files are excluded from Git for repository hygiene; download the official archive directly from the [University of Vigo ShipsEar Portal](http://atlanttic.uvigo.es/underwaternoise/).

* **Segmentation:** Non-overlapping 5-second clips (`263,670` samples each) reconciled via RMS silence pruning (`< 1e-5`) and energy ranking to the exact benchmark distribution (**2,303 clips** across Classes A–E: `385 / 320 / 868 / 498 / 232`).
* **Training Setup:** NVIDIA Tesla T4 GPU · PyTorch · 100 epochs · Batch size `24` · Adam (`lr=1e-4`, `weight_decay=5e-4`) · `CosineAnnealingLR` (`eta_min=1e-6`) · Label Smoothing (`0.05`) · Online SpecAugment (`10%` time/freq).

---

## Repository Structure

```text
uatr-shipsear-pytorch/
├── notebooks/
│   └── UATR_ShipsEar_Pipeline.ipynb        # End-to-end reproducible PyTorch & Librosa pipeline
├── report/
│   └── UATR_ShipsEar_Technical_Report.pdf  # Complete engineering report & per-class analysis
├── data_metadata/
│   ├── ShipsEar_Class_Mapping.csv          # Official 90-file class mapping (IDs 6–96)
│   ├── all_2303_samples_metadata.csv       # 2,303 sliced clip index & RMS energy audit
│   ├── feature_indices/                    # Scaling statistics (min/max/mean/std) for STFT, FBank, MFCC
│   └── splits/                             # Exact Dataset A (random) & Dataset B (chronological) manifests
├── results/
│   ├── Table2_Reproduction_Comparison.csv
│   ├── Final_Baselines_Paper_vs_Reproduced.csv
│   ├── per_class_metrics/                  # Per-class Accuracy, Precision, Recall, F1, Support tables
│   └── model_logs/                         # Architectures, 100-epoch histories, and layer-weight audits
├── assets/                                 # Confusion matrices, convergence curves, sample spectrograms
├── requirements.txt
└── .gitignore
```

---

## Reproducing Results & Pre-Trained Weights

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Obtain the dataset:** Download `shipsEar_AUDIOS.zip` from the [ShipsEar database](http://atlanttic.uvigo.es/underwaternoise/) and place it in `00_Raw_Zip/`.
3. **Run inference or full training:** Open `notebooks/UATR_ShipsEar_Pipeline.ipynb` in Google Colab (T4 GPU recommended).
   * **0-Epoch Verification (`force_retrain=False`):** Download the compressed `*_weights.npz` checkpoints from the **[v1.0-baselines GitHub Release](https://github.com/Raghav1415/uatr-shipsear-pytorch/releases)** and place them in `05_Saved_Models_ResNet18_Table2/` and `05_Saved_Models_Baselines_Phase3/` to reproduce all test metrics without retraining.
   * **Full Training from Scratch:** Set `force_retrain=True` in Sections 13 and 16.

---

## Author & References

* **Lead Engineer & Author:** Raghav Sharma ([GitHub](https://github.com/Raghav1415) · [LinkedIn](https://linkedin.com/in/raghav-sharma15))  
  *Developed as an academic deep learning project at UPES, Dehradun alongside team members Shivani and Dipesh.*
* **References:**
  1. Santos-Domínguez et al. (2016), *ShipsEar: An underwater vessel noise database*, Applied Acoustics, 113, 64–69.
  2. Li et al. (2022), *STM: Spectrogram Transformer Model for Underwater Acoustic Target Recognition*, J. Mar. Sci. Eng., 10(10), 1428.