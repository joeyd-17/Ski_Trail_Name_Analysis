# Ski_Trail_Name_Analysis

This project investigates whether the names of downhill ski trails can predict their difficulty ratings, and whether including the ski resort name improves prediction. It compares three natural language processing (NLP) approaches on North American ski trails and includes follow-up analyses of naming patterns, resort context, and human ratings.

## Research questions

1. What model will have the most success in classifyingf trail difficulty from the name?
2. Does adding the ski resort name improve predictive performance on resorts not seen during training?
   

## Data

The notebook reads `runs.csv` and retains downhill trails using the North American difficulty convention in the United States and Canada, excluding Quebec.  This data  is sourced from OpenSkiData. It removes missing values and exact duplicate combinations of trail name, resort name, and difficulty. Source labels are mapped to four classes:

| Output class | Source labels |
| --- | --- |
| Green | novice, easy |
| Blue | intermediate |
| Black | advanced |
| Double Black | expert, freeride, extreme |

The two input configurations use the same rows and labels:

- **Trail Name:** the `name` field alone.
- **Resort + Trail:** text formatted as `Resort: <resort> Trail Name: <name>`.

Each trail name is treated as a short text document; the collection of training names is the text corpus. Difficulty-class counts and percentages are printed and visualized in the notebook.

## Models

| Model | Approach | Purpose |
| --- | --- | --- |
| TF-IDF + Logistic Regression | `TfidfVectorizer` and class-balanced logistic regression | Test whether individual words and lexical naming patterns predict difficulty. |
| SBERT + Linear SVM | `all-MiniLM-L6-v2` sentence embeddings and class-balanced `LinearSVC` | Test whether semantic similarity adds predictive value beyond shared words. |
| DistilBERT | Fine-tuned `distilbert-base-uncased` sequence classifier | Test whether task-specific transformer fine-tuning improves classification. |

Each model is run once with trail names only and once with resort-plus-trail text, for six model/configuration combinations.

## Evaluation

The notebook uses `GroupShuffleSplit` with `ski_area_names` as the group variable, `test_size=0.20`, and `random_state=42`. Entire resorts are held out from training, so no resort appears in both partitions. The 20% setting refers to groups of resorts, not necessarily 20% of trail rows.

For **TF-IDF + Logistic Regression** and **SBERT + SVM**, five-fold `GroupKFold` cross-validation is performed within the training partition, keeping each resort together in a fold. DistilBERT is trained and evaluated using the held-out partition in the current notebook; it does **not** undergo the same five-fold cross-validation.

The primary comparison metric is **macro F1**, the unweighted mean of the four per-class F1 scores. For each class, precision measures how often predictions of that class are correct, recall measures how many actual members of the class are identified, and F1 is their harmonic mean. Macro F1 gives the rare Double Black class the same importance as the more common classes. The notebook also reports accuracy, macro precision, macro recall, classification reports, and confusion matrices.

A **majority-class baseline** always predicts the most common class in the training labels. In the recorded run, this was Blue, giving approximately **0.42 accuracy** and **0.15 macro F1** on the held-out test set. The baseline is identical for both text configurations because it does not use text features.

## Additional analyses

- **Difficulty distribution:** bar chart of class counts with percentages.
- **Model comparison:** macro F1 and accuracy tables and bar charts for both text configurations.
- **Representative close-reading sample:** a stratified sample of 100 held-out trails, exported as `close_read_sample.csv`, including true labels and trail-name-only predictions.
- **Common versus rare names:** names occurring at least 10 times in the cleaned name data are treated as common; macro F1 is compared between common and uncommon names.
- **Word associations:** terms are counted among correctly classified examples for the selected best model and summarized by difficulty category.
- **Resort-level analysis:** compares name-only versus resort-context predictions for held-out resorts with at least 20 trails.
- **Human comparison:** loads `close_reading.csv` to compare stored model predictions with three human-guess columns (`jmd_guess`, `md_guess`, `jpd_guess`) using accuracy and **weighted F1**. This is a separate metric from the main macro-F1 comparison.

## Files

| File or directory | Role |
| --- | --- |
| `runs.csv` | Required input dataset; must contain `uses`, `difficulty_convention`, `countries`, `regions`, `name`, `ski_area_names`, and `difficulty`. |
| `close_read_sample.csv` | Generated 100-trail sample for close reading. |
| `close_reading.csv` | Separately prepared human-rated sample used by the final analysis; requires `actual`, `tfidf_pred`, `sbert_pred`, `distil_pred`, `jmd_guess`, `md_guess`, and `jpd_guess`. |
| `distilbert_output/` | Hugging Face Trainer output/checkpoints. |
| `final_notebook.md` | Markdown export of the analysis notebook; for execution, use the original Jupyter notebook (`.ipynb`) if available. |

## Setup and execution

Use Python in a Jupyter environment. Install the packages used by the notebook, for example:

```bash
python -m pip install pandas numpy matplotlib scikit-learn sentence-transformers transformers datasets accelerate torch tqdm jupyter
```

1. Put `runs.csv` in the notebook's working directory.
2. Open the executable Jupyter notebook and run the imports, cleaning, helper functions, and model definitions first.
3. Run the main workflow to create the resort-held-out split and train the six configurations. Confirm that `Shared resorts: 0` is printed.
4. Run the class-distribution, baseline, and model-results cells.
5. Run the close-reading sample creation and additional analyses. To run the human-comparison section, provide the completed `close_reading.csv` file.

Training DistilBERT may take considerably longer than the other models, especially without a GPU. Pretrained models may need to be downloaded on first use.

## Interpretation and limitations

- Trail names are short and often ambiguous. Some may suggest difficulty, while others reflect local geography, culture, or history rather than terrain.
- Difficulty classes are imbalanced, especially Double Black; macro F1 helps expose weak minority-class performance but does not eliminate the imbalance.
- Resort-held-out evaluation is intended to test generalization beyond familiar ski areas. It does not prove that all geographic or naming-convention effects have been removed.
- The current DistilBERT implementation evaluates on the held-out test dataset during training (`eval_strategy='epoch'`). For a stricter final assessment, use a separate validation partition drawn only from training resorts and reserve test resorts exclusively for final prediction.
- The notebook chooses the highest-scoring model from held-out test results for some follow-up analyses. Treat those analyses as exploratory rather than an independent confirmation of the selected model's performance.
- The generated `close_read_sample.csv` may differ from an earlier human-rated `close_reading.csv` after changing the split. Human guesses can be retained for the original fixed sample, but old model-prediction columns should not be presented as predictions from the newly trained models without recomputation.
- The last close-reading cell reassigns `results_df` to a human-comparison table. If you need the main six-model results later, preserve them under a separate name before running that cell.

## Reproducibility

The split and several algorithms use `random_state=42`, but complete reproducibility is not guaranteed because transformer training, hardware, and dependency versions may affect results. Record the package versions and the exact input dataset for a reproducible report.
