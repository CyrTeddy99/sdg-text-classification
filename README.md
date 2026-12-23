# Classifying texts by UN Sustainable Development Goals
 
**NLP final project — aivancity, 2026**
Nsangou Abdel Raim · Cyr-Teddy Talantsi
 
Given a short passage from a report or a policy document, which of the UN's **Sustainable Development Goals (SDGs)** does it address?
We compare five families of models on the OSDG Community Dataset, from a TF-IDF baseline to a fine-tuned transformer and a large language model,
choose a final model on defensible criteria, and ship it in a **Gradio app** that classifies whole documents and says *"I am not sure"* when it should.
 
---
 
## Why this project
 
- **Social motivation.** Governments, NGOs and international organisations publish thousands of pages about sustainable development every year.
  Knowing which goals a document actually talks about helps track commitments, find relevant work and spot neglected goals. Doing it by hand does not scale.
- **Technical motivation.** The task is harder than it looks: the 16 goals overlap (poverty, inequality and decent work often appear in the same text),
  and the labels come from volunteers who do not always agree. This makes it a good case for studying **label noise, calibration and when a model should abstain**.
 
## Data
 
[OSDG Community Dataset](OSDG Community Dataset (OSDG-CD)), version 2024-04-01 (CC BY 4.0), by OSDG, UNDP IICPSD SDG AI Lab and PPMI.
43,025 excerpts (3–6 sentences) from 8,192 documents, each with a proposed SDG (1–16; SDG 17 is not included) and the number of volunteers who accepted or rejected it.
 
| Step | Texts |
|---|---|
| Raw dataset | 43,025 |
| Accepted labels only (more "yes" than "no" votes) | 35,626 |
| English only — **final dataset** | **35,516** (7,029 documents) |
 
**Split by source document**, so that no document appears in two parts (excerpts of the same document share very specific words).
Validation and test keep only reliable labels (confidence = yes / (yes + no) ≥ 0.8). The most balanced split was selected among 210 candidates using label proportions only.
 
| Part | Texts | Documents |
|---|---|---|
| Train (all accepted labels) | 25,256 | 5,020 |
| Validation (confidence ≥ 0.8) | 3,410 | 789 |
| Test (confidence ≥ 0.8) | 3,215 | 799 |
 
The dataset itself is **not** in this repository. `data/splits.csv` (text id → split) lets anyone rebuild exactly the same split from the public file.
 
## Results
 
Test set (3,215 texts). Main metric: **macro-F1**, which gives the same weight to every SDG (the classes are imbalanced).
95% confidence intervals by document-level bootstrap.
 
| Model | Test macro-F1 | 95% CI |
|---|---|---|
| TF-IDF (1–2-grams) + logistic regression | 0.839 | [0.800, 0.857] |
| MiniLM sentence embeddings + logistic regression | 0.856 | [0.823, 0.872] |
| **mpnet sentence embeddings + logistic regression** (final model) | **0.872** | [0.840, 0.888] |
| bge sentence embeddings + logistic regression | 0.868 | [0.834, 0.884] |
| RoBERTa-base fine-tuned, high-confidence labels (variant B) | 0.868 | [0.832, 0.885] |
| Qwen2.5-7B-Instruct, zero-shot (1,000-text subset) | 0.723 | [0.675, 0.753] |
| Qwen2.5-7B-Instruct, few-shot (1,000-text subset) | 0.694 | [0.643, 0.724] |
 
Other RoBERTa variants: all accepted labels (A) 0.862, confidence-weighted loss (C) 0.865.
 
### Key findings
 
- **Every model beats TF-IDF, but the best models are statistically tied** (paired bootstrap): mpnet, bge and RoBERTa cannot be separated on the score alone.
- **Trained models beat the LLM by 9 to 20 points**, even the TF-IDF baseline. The LLM understands the SDGs in general, but not OSDG's annotation conventions.
- **Removing doubtful labels** (RoBERTa B) gives a consistent gain on validation over 3 seeds, but almost none on the test (+0.002): it costs nothing and trains 25% faster, but we do not claim it improves performance.
- **The same SDGs are hard for every model** (Spearman rank correlation of per-SDG F1: 0.97 between mpnet and TF-IDF, 0.77 between mpnet and the LLM): SDGs 8, 10, 1 and 11, whose themes overlap.
- **Final model: mpnet + logistic regression**, because it is tied with the best, the **best calibrated** (ECE 0.059 → 0.013 after temperature scaling) and simple (a public encoder plus a 0.12 MB classifier).
- **Selective prediction:** with a confidence threshold of 0.76 chosen on validation, the model answers **80.7% of the test texts with 96.0% accuracy** and defers the rest to a human.
- **Error analysis** (50 random errors read one by one): most errors are texts that legitimately cover several SDGs; about one in five is a true model error, and all of those fall below the confidence threshold.
 
## The app
 
Upload a PDF, Word or text file (or paste a passage): the app splits the document into passages, classifies each one and shows the SDG profile of the document.
Passages whose calibrated confidence is below 0.76 are marked *"not sure"* instead of being forced into a goal.
Example: on the UN *Sustainable Development Goals Report 2025*, 50 of 269 passages are analysed in about 35 seconds and 58% are classified with confidence.
 
The app runs on CPU from Google Colab (`notebooks/07_app.ipynb`), which gives a public Gradio link.
 
## Repository structure
 
```
├── notebooks/
│   ├── 01_eda.ipynb            # exploration, cleaning, document-level split
│   ├── 02_baseline.ipynb       # TF-IDF + logistic regression
│   ├── 03_embeddings.ipynb     # MiniLM, mpnet, bge embeddings + logistic regression
│   ├── 04_roberta.ipynb        # RoBERTa fine-tuning, label-quality variants, seeds
│   ├── 05_llm.ipynb            # Qwen2.5-7B zero-shot and few-shot
│   ├── 06_evaluation.ipynb     # paired bootstrap, calibration, selective prediction, errors
│   └── 07_app.ipynb            # Gradio app
├── app/                        # app.py, requirements.txt, app_config.json
├── data/                       # splits.csv, llm_test_subset.csv (ids only, no texts)
├── reports/                    # results.csv, figures/, error analysis
├── requirements.txt
└── README.md
```
 
## How to reproduce
 
The notebooks were run on **Google Colab** and read and write their files in a Google Drive folder, `MyDrive/nlp_sdg_project/`.
Run them in order: each one uses the files produced by the previous ones.
 
| Notebook | Hardware | Approx. time |
|---|---|---|
| 01 EDA and split (downloads the dataset from Zenodo) | CPU | 5 min |
| 02 Baseline | CPU | 15 min |
| 03 Embeddings | T4 GPU | 20 min |
| 04 RoBERTa | T4 GPU | 1 h 30 (including the seed study) |
| 05 LLM | T4 GPU | 1 h |
| 06 Evaluation | CPU (GPU optional for section 5) | 15 min |
| 07 App | CPU | 5 min |
 
Model files are not stored in this repository. To run the app outside Colab: run notebooks 01–03 and 06, copy `models/emb_mpnet_lr.joblib` from the Drive folder into `app/`, then
 
```bash
pip install -r app/requirements.txt
python app/app.py
```
 
Main libraries: scikit-learn, sentence-transformers, transformers 5, bitsandbytes, gradio.
 
## Limitations
 
- **One label per text**, although many texts cover several SDGs: this explains most of the remaining errors and the ~0.87 ceiling. A multi-label approach is the natural next step.
- **Source bias:** many excerpts come from OECD and UN reports; performance on other kinds of text (news, social media) is unknown.
- English only; no SDG 17; some OCR noise from PDF extraction.
- The LLM few-shot result depends on the examples chosen (a single draw was tested).
 
## Acknowledgements
 
Data: OSDG, UNDP IICPSD SDG AI Lab & PPMI (2024). *OSDG Community Dataset (OSDG-CD)*, version 2024-04-01. Zenodo. https://doi.org/10.5281/zenodo.11441197 — CC BY 4.0.
Models: `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`, `BAAI/bge-base-en-v1.5`, `roberta-base`, `Qwen/Qwen2.5-7B-Instruct` (Hugging Face).
 
## License
 
Code: MIT. Data: CC BY 4.0 (OSDG Community Dataset).
