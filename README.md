# RES-MR++: Explainable and Individually Safe Medication Recommendation

This is the official implementation of **RES-MR++**, a unified two-stage LLM framework with constrained decoding for explainable and individually safe medication recommendation. This repository provides the end-to-end research pipeline, including EHR preprocessing for **MIMIC-III**, **MIMIC-IV**, and **eICU**, **Stage 1: On-Policy Clinical Reasoning Distillation (OCRD)**, **Stage 2: Risk-Aware Policy Optimization (RAPO)**, and prefix-trie constrained inference and evaluation.

---

## 🗺️Overview

**RES-MR++** addresses two key challenges in medication recommendation: *sequence–set desynchronization with opaque reasoning*—where existing models either lack clinician-verifiable diagnostic logic or penalize valid drug permutations under static autoregressive supervision—and *static safety constraints with coarse credit attribution*—where patient-agnostic DDI limits and trajectory-level RL fail to optimize individualized risk–benefit trade-offs without reward hacking or reasoning collapse. Built on a single autoregressive LLM backbone, **RES-MR++** unifies a two-stage training paradigm with constrained inference:

<div align="center">
  <img src="docs/overview.png" alt="RES-MR++ Framework Overview" width="95%">
</div>

---

## 💡 Key Contributions

- **Unified Single-Head Explainable Prescribing Framework:** Integrates explicit clinical reasoning generation, order-invariant medication set learning, and personalized risk-benefit optimization into a compact autoregressive LLM without external classification heads or inference-time retrieval overhead.
- **Set-Aware On-Policy Clinical Reasoning Distillation (OCRD):** Introduces self-teacher cold-start warmup combined with nearest-permutation projection, medication prefix-trie calibrated reverse KL, on-policy set completion, and reasoning anchoring to eliminate sequence–set desynchronization and exposure bias.
- **Fine-Grained Risk-Aware Policy Optimization (RAPO):** Combines dual-factor drug disentanglement, patient-specific efficacy/risk prototypes, quantile-calibrated personalized risk boundaries, adaptive reward shaping with asymmetric clipping, and balanced drug-level credit assignment with decoupled reasoning KL regularization to suppress high-risk or redundant drugs while shielding essential therapies.
- **Valid Closed-Vocabulary Constrained Inference:** Applies prefix-trie constrained decoding over the standardized drug vocabulary during inference to emit clinically verifiable rationales alongside valid, duplicate-free prescriptions.

---

## 🛠️ Installation & Setup

### 1. Clone the Repository

```shell
git clone https://github.com/yizhilurenjia/RES-MRpp.git
cd RES-MRpp
```

### 2. Environment Requirements

All experiments were verified with **Python 3.12** and **PyTorch 2.8** (CUDA-enabled GPUs; our experiments used NVIDIA RTX 5090 32 GB GPUs):

```shell
conda create -n resmrpp python=3.12 -y
conda activate resmrpp

# Install PyTorch (adjust CUDA index URL to match your driver)
pip install torch==2.8.0
```

---

## 🗂️ Data Preparation

1. **Obtain Dataset Access:** Request credentialed access to [MIMIC-III](https://physionet.org/content/mimiciii/), [MIMIC-IV](https://physionet.org/content/mimiciv/), and [eICU](https://physionet.org/content/eicu-crd/) via PhysioNet, and place the extracted raw CSV tables under `data/input/`.

2. **External Drug Mapping Files:** Place `drugbank_drugs_info.csv`, `drugbank2name.csv`, `ndc2db_all.csv`, and `ddi_data_all.csv` in `data/input/`.

3. **EHR & DDI Preprocessing:** 
   
   ```shell
   python data/mimic3.py
   # python data/mimic4.py
   # python data/eICU.py
   ```

4. **Clinical Note Summarization & Auxiliary Data Utilities (Optional):**
   
   ```shell
   python data/LLM/ehrsummary.py
   python data/LLM/synthesis_reasoning.py
   ```

5. **PrimeKG Knowledge Graph & Entity Matching Setup:**
   
   ```shell
   python data/GraphRAG/build_kg.py
   python data/GraphRAG/hybrid_retriever.py
   ```

6. **Build Dual-Factor Disentanglement (DFD) Training Data & Embeddings:** 
   
   ```shell
   python data/Disent/build_dataset.py
   python data/Disent/build_embeddings.py
   ```

7. **Assemble & Split Dataset Records:**
   
   ```shell
   python data/SFT/sft_data.py
   python data/SFT/split.py
   ```

---

## 🔥 Training & Inference

### Step 1: Dual-Factor Disentanglement (DFD) Pretraining

```shell
cd code/DFD
# Set DATA_DIR and OUTPUT_DIR inside train.sh, then run:
bash train.sh
```

---

### Step 2: On-Policy Clinical Reasoning Distillation (OCRD)

1. **Self-Teacher Cold-Start Warmup:** 
   
   ```shell
   python code/OCRD/warmup.py \
     --project-root /path \
     --output-dir /path
   ```

2. **Set-Aware On-Policy Self-Distillation (OPSD):**
   
   ```shell
   python code/OCRD/opsd.py \
     --project-root /path \
     --run-dir /path
   ```

---

### Step 3: Risk-Aware Policy Optimization (RAPO)

1. **Build Disentangled Drug Risk & Efficacy Cache:** 
   
   ```shell
   python code/RAPO/build_cache.py 
   ```

2. **Run Balanced Drug-Level RAPO Training:** 
   
   ```shell
   python code/RAPO/rapo.py \
     --project-root /path \
     --stage1-ckpt /path/best_ckpt \
     --run-dir /path
   ```

---

### Step 4: Inference

```shell
python code/RAPO/infer.py \
  --checkpoint /path/stage2/rapo/best_ckpt \
  --input /path/to/sft_training_data_test.jsonl \
  --output-dir /path/eval/test_pred
```
