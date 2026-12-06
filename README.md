# BMI 6334: Deep Learning in Biomedical Informatics (Fall 2025)

Coursework for BMI 6334 at UTHealth Houston, by Li-Ting Ku. The main piece is the **final project**, which compares a deep learning model for tabular data with a random forest on patient-reported health data. The homework notebooks cover transfer learning for medical images, neural networks in PyTorch, recurrent networks for text and GPU computing.

---

## Final project: Predicting treatments and conditions in autoimmune and invisible illnesses

📄 [Report (PDF)](Final_Project/Final_Report_TabNet_vs_RandomForest.pdf) · 🌐 [Project summary on my website](https://litingku.github.io/projects/tabnet-vs-random-forest/)

### Question

People with autoimmune and "invisible" illnesses, such as fibromyalgia, lupus and rheumatoid arthritis, often track their symptoms in apps, but treatment is usually adjusted only after symptoms get worse. This project asks:

1. Can a patient's **treatment** be predicted from their logged symptoms and conditions?
2. Can a patient's **condition** be predicted from their symptoms alone?
3. On this kind of tabular health data, does a **deep learning model built for tables (TabNet)** outperform a **random forest**?

### Data

The [Flaredown Autoimmune Symptom Tracker dataset](https://www.kaggle.com/datasets/flaredown/flaredown-autoimmune-symptom-tracker) (Kaggle) has 350,000+ check-ins from 16,000+ patients, with symptoms, conditions, treatments and triggers such as weather and food.

- **Cohort:** users in the United States aged 18–60 with symptoms, conditions and treatments recorded.
- **Features:** the 100 most frequent symptoms, conditions and treatments, one-hot encoded.
- **Split:** 70% training, 15% validation and 15% test, stratified.

The data are not included in this repository. Download `export.csv` from Kaggle to rerun the notebooks.

### Methods

| Notebook | Model |
|---|---|
| [`Final_Project/TabNet.ipynb`](Final_Project/TabNet.ipynb) | Data cleaning and exploration, then **TabNet** (`pytorch-tabnet`), with hyperparameters (batch size, decision-layer width, number of decision steps, sparsity and learning rate) tuned using **Optuna** over 50 trials. Evaluated with accuracy and one-vs-rest multi-class ROC curves. |
| [`Final_Project/Random_Forest.ipynb`](Final_Project/Random_Forest.ipynb) | **Random forest** baseline (100 trees, scikit-learn) on the same features and splits, with Gini feature importance. Also includes an exploratory **LSTM** (TensorFlow/Keras) that tries to model the sequence of check-ins. |

### Results

| Task | TabNet (validation / test accuracy) | Random forest (validation / test accuracy) |
|---|---|---|
| Treatment from symptoms and conditions | 86.5% / 86.0% | **88.3% / 88.0%** |
| Condition from symptoms | 88.1% / 88.2% | **89.1% / 89.2%** |

- **The random forest slightly outperformed TabNet on both tasks**, by about 1–2 percentage points. This matches the common finding that tree ensembles remain strong on tabular data.
- **TabNet still separated many classes well**, with one-vs-rest AUCs around 0.97–0.99 (for example, acetaminophen among treatments, and adult ADHD and acne among conditions).
- **Batch size** was the most influential TabNet hyperparameter in both tasks.
- **Headache, fatigue and joint pain** were the strongest predictors in the random forest.

### Limitations

- **Class imbalance:** rare symptoms, conditions and treatments are harder to predict, and overall accuracy can hide this.
- **Time:** check-ins happen at irregular intervals. The LSTM did not work well with the data available.
- **Self-reported data:** patients log symptoms in different ways, which can bias the results.

---

## Homework

| Notebook | Topic |
|---|---|
| [`HW2_Classifying_retina_images_with_transfer_learning.ipynb`](HW2_Classifying_retina_images_with_transfer_learning.ipynb) | Classifying retina images with transfer learning (fastai) |
| [`HW3b.ipynb`](HW3b.ipynb) | Building and training a neural network classifier in PyTorch on simulated 2-D data |
| [`HW4.ipynb`](HW4.ipynb) | Character-level recurrent neural network for text generation, trained on MEDLINE text (PyTorch) |
| [`HW5_Retina_image_analysis_LK_.ipynb`](HW5_Retina_image_analysis_LK_.ipynb) | Retina image analysis: predicting disease severity with a different pretrained CNN in place of Inception V3, including class balancing |
| [`Li_Ting_Ku_Copy_of_Tutorial_of_Neural_Style_Transfer.ipynb`](Li_Ting_Ku_Copy_of_Tutorial_of_Neural_Style_Transfer.ipynb) | Neural style transfer in PyTorch (worked through the PyTorch tutorial) |
| [`Li_Ting_Ku_Why_GPU.ipynb`](Li_Ting_Ku_Why_GPU.ipynb) | GPU vs. CPU run time for matrix multiplication (TensorFlow) |

The notebooks were written for **Google Colab**. Some mount Google Drive to load data, which is not included here.
