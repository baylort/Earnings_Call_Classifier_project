# Earnings Call Evasion Classifier

This project builds a machine learning system that detects when company leaders directly answer, partially avoid, or fully evade analyst questions during earnings call Q&A.

The goal is to turn corporate communication quality into a measurable signal that investors, analysts, and firms could use to evaluate transparency at scale.

---

## Project Summary

In earnings calls, analysts often ask company leaders direct questions about performance, risks, forecasts, margins, strategy, or operations. Sometimes the answer directly addresses the question. Other times, the response sounds polished but avoids the specific issue being asked.

This project classifies executive responses into three categories:

| Label | Meaning |
|---|---|
| **Direct** | The response clearly answers the question with relevant and specific information. |
| **Partially Evasive** | The response addresses the general topic but avoids part of the specific question. |
| **Fully Evasive** | The response does not answer the question or shifts away from the topic. |

The project compares general-purpose GenAI models against a fine-tuned specialist model to determine which approach is more accurate, faster, cheaper, and more realistic for deployment.

---

## Why This Matters

Corporate communication is often treated as qualitative and subjective. This project shows how language from earnings calls can be converted into structured data.

A system like this could help:

- investors identify when management avoids important questions
- analysts compare communication quality across firms
- portfolio managers track transparency trends over time
- firms monitor changes in executive communication
- quantitative teams turn earnings call language into usable signals

The broader business value is that evasiveness can become something measurable instead of something based only on human judgment.

---

## Final Result

The fine-tuned specialist model performed better than the general-purpose GenAI models on the human-labeled holdout set.

The main takeaway is that GenAI models are useful for labeling support, auditing, and borderline review, but the fine-tuned RoBERTa model is the better choice for repeated, scalable deployment.

**Recommended deployment:** fine-tuned RoBERTa classifier  
**Best use of GenAI:** support tasks such as initial labeling, reviewing hard examples, and improving the codebook

---

## Repository Structure

```text
Earnings_Call_Classifier_project/
├── Code + Artifacts/
│   ├── Colab_Notebooks/
│   │   ├── 01_Exploratory_and_Data_Preparation.ipynb
│   │   ├── 02_GenAI_Benchmark.ipynb
│   │   ├── 03_Fine_Tuned_Model_Training_and_Configuration.ipynb
│   │   ├── 04_Run_Fine_Tuned_Model_On_Specific_Examples.ipynb
│   │   ├── 05_Error_Analysis_on_Fine_Tuned_Model.ipynb
│   │   └── 06_Final_Comparison_and_Recommendation.ipynb
│   │
│   ├── Datasets/
│   │   ├── AI_Labeling_On_Holdout/
│   │   ├── Error_analysis_results/
│   │   ├── Final_Comparison_Results/
│   │   ├── holdout_human_labeled_FINAL.csv
│   │   ├── train_data.csv
│   │   └── test_data.csv
│   │
│   ├── README_HOW_TO_RUN.pdf
│   └── roberta_multilabel/
│       └── performance/
│
├── Executive_Memo/
│   └── COMP 488 Executive Memo.pdf
│
├── Presentation/
│   └── Signal Through the Noise A Dual-Dimension Evasion Classifier. (1).pptx
│
├── Technical appendix/
│   ├── Labeling Codebook.pdf
│   └── Technical Appendix.pdf
│
├── README.md
├── .gitignore
└── requirements.txt
```

---

## Notebook Guide

The notebooks are numbered in the order they should be reviewed.

### 1. Exploratory and Data Preparation

**File:** `01_Exploratory_and_Data_Preparation.ipynb`

This notebook prepares the data for modeling. It reviews the structure of the dataset, cleans the fields, standardizes labels, and gets the train, test, and holdout datasets ready for later experiments.

### 2. GenAI Benchmark

**File:** `02_GenAI_Benchmark.ipynb`

This notebook tests multiple GenAI models on the holdout set. It compares models from different providers and records accuracy, macro F1, MCC, runtime, estimated cost, and agreement with human labels.

### 3. Fine-Tuned Model Training and Configuration

**File:** `03_Fine_Tuned_Model_Training_and_Configuration.ipynb`

This notebook trains the specialist classifier using RoBERTa. It includes the model setup, training configuration, evaluation process, and saved performance outputs.

### 4. Run Fine-Tuned Model on Specific Examples

**File:** `04_Run_Fine_Tuned_Model_On_Specific_Examples.ipynb`

This notebook demonstrates how the final model can be used on individual earnings-call Q&A examples. It is meant to make the project easier to understand and show how a user would apply the classifier.

### 5. Error Analysis on Fine-Tuned Model

**File:** `05_Error_Analysis_on_Fine_Tuned_Model.ipynb`

This notebook reviews where the fine-tuned model makes mistakes. It looks at high-confidence errors, borderline examples, class-level error patterns, and common confusion between Direct and Partially Evasive answers.

### 6. Final Comparison and Recommendation

**File:** `06_Final_Comparison_and_Recommendation.ipynb`

This notebook compares the best GenAI model against the fine-tuned specialist model. It answers which approach is better, cheaper, faster, more reproducible, and more realistic for deployment.

---

## Data

The project uses earnings call Q&A examples labeled as:

- Direct
- Partially Evasive
- Fully Evasive

The main datasets included are:

| File | Purpose |
|---|---|
| `train_data.csv` | Training data for the fine-tuned classifier |
| `test_data.csv` | Validation/testing data used during model development |
| `holdout_human_labeled_FINAL.csv` | Human-labeled holdout set for final evaluation |
| `genai_benchmark_summary.csv` | Summary of GenAI model performance |
| `full_holdout_predictions_all_models.csv` | Combined GenAI predictions on the holdout set |
| `cost_time_log.xls` | Cost and runtime tracking |
| `final_model_comparison_table.csv` | Final comparison between GenAI and specialist models |

---

## Model Approach

This project compares two main approaches.

### 1. General-Purpose GenAI Labeling

Several GenAI models were tested on the same holdout data using a consistent prompt and label schema. The purpose was to see how well large language models could classify evasiveness without task-specific fine-tuning.

The GenAI benchmark considered:

- accuracy
- macro F1
- Matthews correlation coefficient
- average runtime
- estimated cost
- agreement with human labels

### 2. Fine-Tuned Specialist Classifier

The specialist model was based on `roberta-large` and fine-tuned for three-class classification.

The model was trained to classify each question-answer pair as:

- Direct
- Partially Evasive
- Fully Evasive

This approach required more setup, but it produced stronger performance and much faster inference once trained.

---

## Evaluation Metrics

The project uses several metrics because the dataset is imbalanced and accuracy alone can be misleading.

| Metric | Why It Matters |
|---|---|
| **Accuracy** | Overall percentage of correct predictions |
| **Macro F1** | Gives equal importance to each class, including the rare Fully Evasive class |
| **MCC** | A strong overall metric for imbalanced classification problems |
| **Precision** | Measures how reliable predictions are for each class |
| **Recall** | Measures how many true examples of each class the model catches |
| **Krippendorff's Alpha** | Measures agreement between model labels and human labels |

Macro F1 and MCC are especially important because Fully Evasive examples are much less common than Direct and Partially Evasive examples.

---

## Key Findings

The main findings were:

- The fine-tuned specialist model outperformed the GenAI models on the holdout set.
- GenAI models were useful, but they were less consistent on borderline cases.
- The most common confusion was between Direct and Partially Evasive.
- The fine-tuned model was much faster at inference once trained.
- GenAI models are better suited for support tasks rather than the final production classifier.
- Human label quality and a clear codebook were critical to improving results.

---

## Business Recommendation

For a real firm, the best deployment strategy would be to use the fine-tuned RoBERTa classifier as the main scoring system.

A firm could use the classifier to:

- score earnings call responses in real time
- flag potentially evasive answers for analyst review
- track communication quality across companies and sectors
- build historical transparency scores
- compare communication patterns across executives
- connect evasiveness trends to financial or market outcomes

GenAI models could still play a useful role, but mainly as a secondary support tool. For example, GenAI could help review borderline examples, explain difficult cases, or assist with future label expansion.

---

## How to Run

### Option 1: Open in Google Colab

The easiest way to run the project is to open the notebooks in Google Colab.

Recommended order:

1. `01_Exploratory_and_Data_Preparation.ipynb`
2. `02_GenAI_Benchmark.ipynb`
3. `03_Fine_Tuned_Model_Training_and_Configuration.ipynb`
4. `04_Run_Fine_Tuned_Model_On_Specific_Examples.ipynb`
5. `05_Error_Analysis_on_Fine_Tuned_Model.ipynb`
6. `06_Final_Comparison_and_Recommendation.ipynb`

Some notebooks may require updating the base file path depending on where the repository is saved.

### Option 2: Run Locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Earnings_Call_Classifier_project.git
cd Earnings_Call_Classifier_project
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Then open the notebooks:

```bash
jupyter notebook
```

---

## Requirements

The project uses Python and common data science / machine learning libraries.

Main packages:

```text
pandas
numpy
scikit-learn
torch
transformers
datasets
krippendorff
openpyxl
matplotlib
jupyter
```

---

## Important Note on Model Files

This repository includes model performance outputs, predictions, training history, and evaluation files.

It does **not** include large saved model weight files such as:

```text
model.safetensors
pytorch_model.bin
checkpoint folders
```

Those files are usually too large for normal GitHub storage. If the full trained model is needed, it should be stored separately using Google Drive, Dropbox, Hugging Face, or another file hosting service.

Included performance files are located in:

```text
Code + Artifacts/roberta_multilabel/performance/
```

---

## Deliverables Included

This repository includes the major project deliverables:

- clean Colab notebooks
- human-labeled holdout data
- train/test datasets
- GenAI benchmarking outputs
- cost and runtime logs
- fine-tuned model performance outputs
- error analysis files
- final comparison and recommendation files
- executive memo
- technical appendix
- labeling codebook
- final presentation

---

## Project Status

This project was completed as a final data science / machine learning project focused on natural language processing, classification, model comparison, and business application.

The final recommendation is to deploy the fine-tuned specialist model for scalable evasiveness detection, while using GenAI as a support tool for labeling, auditing, and reviewing uncertain examples.

---

## Author

**Baylor Texer**  
University of North Carolina at Chapel Hill  
Computer Science and Information Science
