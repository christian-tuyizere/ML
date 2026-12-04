# Rubric map

| Criterion | Evidence |
|---|---|
| A. Real-world problem (3) | Slides 2 and 10 define the agent use case and limits; report §1. |
| B. Dataset (4) | Slide 3, report §2, and `output/metrics.json` describe the EAC catalog, hierarchy, historical examples, targets, and counts. |
| C. Preprocessing (6) | Slide 4 and `train_model.py` preserve leading zeroes, validate data, assemble hierarchy text, avoid chapter-label leakage, and define separate evaluation splits. |
| D. Algorithm (4) | Slide 5 and report §3 explain supervised chapter classification with TF-IDF + SGD log-loss, followed by within-chapter tariff-line ranking. |
| E. Training and tuning (4) | Slide 6 and `output/metrics.json` show stratified 80/20 holdout, training/development partitions, selected regularization, saved model, reload check, and internal results. |
| F. Evaluation (5) | Slides 6–8 and `output/heldout_evaluation.csv` report internal catalog classification and the separate historical declaration agreement, with caveats. |
| G. Deployment (4) | Slide 9, `app.py`, and README show local Flask single-item and CSV batch use, top chapter, and ranked EAC tariff candidates. |

Historical declaration labels are not claimed as ground truth. The report explains the small two-document sample, missing catalog codes, low agreement, and need for expert-verified labels.
