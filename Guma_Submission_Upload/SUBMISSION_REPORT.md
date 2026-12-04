# Guma: EAC Tariff Classification Assistant

**Student:** TUYIZERE Christian · **Registration:** 26020106  
**Department / programme:** AIT TECHNOLOGY · **Academic year:** 2026-2027  
**Assessment:** Machine Learning Practical Exam

## 1. Problem and objective

Customs product descriptions can omit composition, function, and intended use. Guma applies supervised machine learning to predict a 2-digit HS chapter and then ranks likely 8-digit EAC tariff lines for an agent to inspect. A human must verify product facts, applicable General Rules for Interpretation, and Section, Chapter, and Subheading Notes. The prototype does not determine duty or replace a customs professional.

## 2. Data and preparation

The catalog contains **5,708 unique 8-digit tariff lines**, built from the supplied EAC CET 2022 base and structural/description updates through June 2025. These active lines represent **96 chapters**; the provided HS hierarchy has 97 chapter entries. The catalog has no missing code/description cells, duplicate rows, duplicate codes, or empty descriptions.

The separate `harmonized-system.csv` contains 6,940 rows: 97 chapters, 1,229 headings, one five-digit row, and 5,613 subheadings. Text features combine each tariff line description with available 6- and 4-digit parent wording. The chapter label itself and chapter-parent wording are excluded to prevent direct target leakage. Codes are kept as strings to preserve leading zeros.

The declaration sample has **45 anonymized item lines from two historical Gadi customs documents**. There are 43 unique description strings. Codes are retained as declared, not verified truth. Two repeated descriptions are grouped into the held-out partition. A seeded split assigns 21 rows to development and 24 to test, yielding 22 unique held-out descriptions.

## 3. Supervised classification method

The primary ML model predicts the 2-digit HS chapter derived from each EAC 8-digit catalog code. A character TF-IDF vectorizer (2–5 character n-grams, sublinear term frequency) turns descriptions and parent-heading text into sparse numeric features. An SGD classifier with log-loss, balanced class weights, and deterministic random state estimates a score for each represented chapter. The classifier is trained on tariff catalog examples, not on the small declaration set.

The catalog is split stratified by chapter into 4,566 training rows and 1,142 internal test rows. A development split inside training uses 3,652 fit rows and 914 tuning rows. The `C`-equivalent regularization setting is selected from 0.1, 1, and 10 by macro-F1 then top-one accuracy. The selected setting is 10. The final classifier is refit using the full tariff catalog for the app.

For the detailed tariff line, Guma ranks descriptions by character TF-IDF cosine similarity, restricted to the classifier's top three chapters. This is a two-stage classifier-and-ranker system; the 8-digit code itself is not learned as a conventional supervised target because the catalog supplies only one description per unique line.

## 4. Evaluation

### Internal catalog chapter holdout

| Measure | Result |
|---|---:|
| Chapter top-one accuracy | 99.65% (1,138/1,142) |
| Macro-F1, top one | 0.9933 |
| Chapter appears in top three | 100% (1,142/1,142) |
| Chapter appears in top five | 100% (1,142/1,142) |

This split tests prediction for held-out tariff rows drawn from the same known catalog. It is an easier, catalog-internal task: many line descriptions and their parent wording strongly identify their chapter. It must not be interpreted as real-world accuracy on novel shipping descriptions.

### Historical declaration holdout

The chapter shortlist size was selected on development declarations only. On 22 distinct held-out descriptions, the chapter classifier and within-chapter ranker produced:

| Measure | Result |
|---|---:|
| Same chapter at top one | 7/22 (31.8%) |
| Declared chapter in top three | 10/22 (45.5%) |
| Exact declared 8-digit code at rank one | 0/22 (0.0%) |
| Exact declared code in top five | 3/22 (13.6%) |

These are agreement measures against unverified codes on the declarations, not legal accuracy. The low exact-code agreement does not support autonomous filing. The 22 distinct examples come from only two documents, so results are highly uncertain and may not represent broader goods. Some codes may be absent from this tariff edition; only 42 of 45 declared lines were found in the included catalog.

For example, `TIE ROD ENDS` was declared as `73029000`. The pilot's top candidate is not sufficient for a decision. This short description lacks details such as material, exact function, and intended use; such examples need expert adjudication before they can be treated as training truth.

## 5. Application and reproducibility

`app.py` loads the serialized classifier and catalog, accepts one product description or a CSV of up to 200 descriptions, shows the predicted chapter and alternatives, then returns five tariff candidates. Scores are uncalibrated. The local app binds to `127.0.0.1:8501`; it sends no shipment data to an external service. `train_model.py` records deterministic splits and metrics, saves the model, reloads it, and checks that a probe chapter prediction is preserved.

## 6. Limitations and next work

The declaration sample is small and not independently labeled; product descriptions lack important attributes; chapter model scores are not calibrated; tariff classification requires legal interpretation; and new tariff amendments are outside the included vintage. Next, obtain expert-reviewed classifications, capture material/composition, function, and use, separate train and test by distinct goods and time, and evaluate on later shipments with more examples per chapter. Duty calculation and invoice OCR are outside scope.

## 7. Marking checklist

The editable 10-slide presentation explains the problem, sources, preparation, supervised algorithm, parameter selection, both evaluation settings, limits, and deployment. `RUBRIC_MAP.md` maps criteria A–G to the report, code, and artifacts.
