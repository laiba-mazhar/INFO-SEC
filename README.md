# 📘 Detecting Adversarial Data Poisoning in Federated Learning using Independent Class-wise Coherence Score (ICS)

---

## 📌 Overview

Federated Learning (FL) enables collaborative model training without sharing raw data, preserving privacy in distributed environments. However, FL is highly vulnerable to **adversarial data poisoning attacks**, such as targeted label-flipping and backdoor insertion, where malicious clients manipulate local datasets to corrupt the global model.

This project proposes **Independent Class-wise Coherence Score (ICS)**, a robust client verification and aggregation mechanism designed to detect and suppress malicious client contributions in FL. Unlike prior global coherence approaches, ICS evaluates **each client independently for every class** using **adversarial probe samples**, enabling accurate detection of targeted attacks.

ICS is validated on **MNIST, EMNIST, and CIFAR-10** datasets under simulated federated learning settings.

---

## 🔑 Key Contributions

* **Independent Class-wise Coherence Score (ICS)**
  A per-client, per-class coherence matrix instead of a single global score.

* **Adversarial Probing using MI-FGSM**
  Clients are evaluated using adversarial samples rather than clean data.

* **Multi-metric Scoring Framework**
  ICS integrates:

  * Output Consistency (OC)
  * Prediction Confidence (CONF)
  * Inverse Entropy (1–ENT)
  * Noise-based Prediction Consistency (CONS)

* **Selective Aggregation Mechanism**
  Clients with low coherence scores contribute minimally to the global update.

* **Extensive Evaluation & Ablation Study**
  Demonstrates robustness across datasets and attack scenarios.

---

## 🧠 Methodology Summary

### Federated Learning Pipeline

```
Client Datasets
      ↓
Local Training (Benign / Poisoned)
      ↓
Client Models
      ↓
Adversarial Probe Generation (MI-FGSM)
      ↓
ICS Computation (per-client, per-class)
      ↓
ICS Weighting (α)
      ↓
Selective Aggregation
      ↓
Global Model Update
```

---

### Independent Class-wise Coherence Score (ICS)

For each client *i* and class *c*, ICS is computed as:

```
ICS_{i,c} = w1 · OC_{i,c} + w2 · CONF_{i,c} + w3 · (1 − ENT_{i,c}) + w4 · CONS_{i,c}
```

**Weights used:**

```
[w1, w2, w3, w4] = [0.45, 0.25, 0.15, 0.10]
```

---

## 📊 Datasets Used

| Dataset  | Classes | Input Size | Description                  |
| -------- | ------- | ---------- | ---------------------------- |
| MNIST    | 10      | 32×32×1    | Handwritten digits           |
| EMNIST   | 47      | 32×32×1    | Handwritten letters & digits |
| CIFAR-10 | 10      | 32×32×3    | Natural object images        |

All datasets are resized, normalized, and partitioned using **label-skew non-IID distribution**.

---

## 🧪 Experimental Setup

### Hardware

* OS: Windows 11 Home (25H2)
* GPU: NVIDIA CUDA-enabled GPU (CUDA 11.8)
* CPU: Multi-core x64 processor
* RAM: ≥ 16 GB recommended

### Software

* Python 3.10
* PyTorch 2.7.1 + CUDA 11.8
* torchvision
* NumPy, Pandas, Matplotlib
* scikit-learn

---

## ⚙️ Configuration (Default)

| Parameter    | Value                   |
| ------------ | ----------------------- |
| Clients      | 15                      |
| FL Rounds    | 20                      |
| Local Epochs | 1                       |
| Batch Size   | 64                      |
| Optimizer    | SGD                     |
| Attack Type  | Targeted label flipping |
| Attack Ratio | 20%                     |
| EMA α        | 0.6                     |

---

## 📈 Results Summary

| Dataset  | Final Accuracy | Final ASR |
| -------- | -------------- | --------- |
| MNIST    | ~75%           | ↓ to 0.19 |
| EMNIST   | ~43%           | ↓ to 0.36 |
| CIFAR-10 | ~22%           | ↓ to 0.64 |

ICS consistently reduces Attack Success Rate while maintaining or improving global accuracy.

---

## 🔬 Ablation Study

Five variants were evaluated:

* `full_ics`
* `no_ent`
* `no_cons`
* `no_rep`
* `global_cs_only`

**Key Finding:**
Removing any ICS component degrades robustness; global coherence alone performs worst, validating the necessity of class-wise scoring.

---

## 📂 Repository Structure (Recommended)

```
ICS-Project/
│
├── ics_federated_experiment.py     # Main FL + ICS implementation
├── run_ablation_grid.py            # Ablation study runner
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── data/                           # Auto-downloaded datasets (gitignored)
│
├── results/
│   ├── MNIST/
│   ├── EMNIST/
│   ├── CIFAR10/
│   └── ablation/
│
├── figures/
│   ├── convergence_plots/
│   ├── ics_heatmaps/
│   └── ablation_charts/
│
├── docs/
│   ├── paper.pdf
│   ├── diagrams/
│   └── presentation/
│
└── .gitignore
```

---

## 🚀 How to Run

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run Full Experiments

```bash
python ics_federated_experiment.py
```

### 3️⃣ Run Ablation Study

```bash
python run_ablation_grid.py
```

Results are saved automatically in the `results/` directory.


## 🧑‍🤝‍🧑 Authors

* **Laiba Mazhar** (22i-1855)
* **Tashfeen Abbasi** (22i-2041)
* **Ahmad Mehmood** (22i-1915)

Department of BS Data Science (BSDS)
Information Security 
Fall 2025

---

## 📜 License

This project is released for **academic and research purposes only**.
Please cite appropriately if used in derivative work.
