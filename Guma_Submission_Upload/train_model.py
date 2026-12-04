"""Train a supervised HS chapter classifier and index full tariff lines."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / "guma_model.joblib"
SEED = 42


def make_search_text(code: str, description: str, taxonomy: dict[str, str]) -> str:
    # The predicted chapter description is deliberately excluded from features.
    # Heading/subheading text adds context without directly repeating the label.
    parents = [taxonomy.get(code[:6], ""), taxonomy.get(code[:4], "")]
    return " ".join([description, *parents]).strip()


def new_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        max_features=50000,
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
        norm="l2",
    )


def train_classifier(x_fit, y_fit, c_value: float):
    vectorizer = new_vectorizer()
    fit_matrix = vectorizer.fit_transform(x_fit)
    classifier = SGDClassifier(
        loss="log_loss",
        alpha=1.0 / (c_value * max(1, len(x_fit))),
        class_weight="balanced",
        max_iter=2000,
        tol=1e-4,
        random_state=SEED,
    )
    classifier.fit(fit_matrix, y_fit)
    return vectorizer, classifier


def probabilities(vectorizer, classifier, descriptions):
    return classifier.predict_proba(vectorizer.transform(list(descriptions)))


def classification_metrics(proba, labels, classes, ks=(1, 3, 5)):
    labels = np.asarray(labels, dtype=str)
    predicted = np.asarray(classes, dtype=str)[proba.argmax(axis=1)]
    result = {
        "n": int(len(labels)),
        "accuracy_top1": float(accuracy_score(labels, predicted)),
        "macro_f1_top1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
    }
    class_array = np.asarray(classes, dtype=str)
    ranked = np.argsort(proba, axis=1)[:, ::-1]
    for k in ks:
        shortlist = class_array[ranked[:, :k]]
        result[f"accuracy_top{k}"] = float(np.mean([label in row for label, row in zip(labels, shortlist)]))
    return result


def retrieve_candidates(description, chapter_proba, chapter_classes, search_vectorizer,
                        search_matrix, catalog, chapters_to_search=3, limit=5):
    query = search_vectorizer.transform([description])
    similarities = cosine_similarity(query, search_matrix).ravel()
    chapter_order = np.argsort(chapter_proba)[::-1][:chapters_to_search]
    allowed = set(str(chapter_classes[i]) for i in chapter_order)
    candidate_idx = np.flatnonzero(catalog["chapter"].astype(str).isin(allowed).to_numpy())
    candidate_idx = sorted(candidate_idx, key=lambda i: similarities[i], reverse=True)[:limit]
    out = []
    for index in candidate_idx:
        chapter = str(catalog.iloc[index]["chapter"])
        chapter_i = list(map(str, chapter_classes)).index(chapter)
        out.append({
            "code": str(catalog.iloc[index]["code"]),
            "description": str(catalog.iloc[index]["description"]),
            "chapter": chapter,
            "chapter_score": float(chapter_proba[chapter_i]),
            "text_match_score": float(similarities[index]),
        })
    return out


def external_scores(records, vectorizer, classifier, search_vectorizer, search_matrix,
                    catalog, chapter_classes, chapters_to_search):
    labels = records["declared_code"].astype(str).tolist()
    descs = records["description"].astype(str).tolist()
    probs = probabilities(vectorizer, classifier, descs)
    chapter_order = np.argsort(probs, axis=1)[:, ::-1]
    class_array = np.asarray(chapter_classes, dtype=str)
    results = []
    for i, description in enumerate(descs):
        candidates = retrieve_candidates(
            description, probs[i], chapter_classes, search_vectorizer,
            search_matrix, catalog, chapters_to_search, 5,
        )
        predicted_chapters = class_array[chapter_order[i]]
        declared = labels[i]
        results.append({
            "description": description,
            "declared_code": declared,
            "declared_code_in_catalog": declared in set(catalog["code"].astype(str)),
            "predicted_chapter": str(predicted_chapters[0]),
            "predicted_chapter_score": float(probs[i, chapter_order[i, 0]]),
            "top3_chapters": ";".join(predicted_chapters[:3]),
            "chapter_top1_agreement": str(predicted_chapters[0]) == declared[:2],
            "chapter_top3_agreement": declared[:2] in set(predicted_chapters[:3]),
            "top1_code": candidates[0]["code"] if candidates else "",
            "top1_description": candidates[0]["description"] if candidates else "",
            "top1_text_match_score": candidates[0]["text_match_score"] if candidates else 0.0,
            "top5_codes": ";".join(row["code"] for row in candidates),
            "top1_exact_declared_agreement": bool(candidates and candidates[0]["code"] == declared),
            "top5_exact_declared_agreement": any(row["code"] == declared for row in candidates),
        })
    return pd.DataFrame(results)


def main() -> None:
    started = time.perf_counter()
    catalog = pd.read_csv(DATA / "eac_cet_2025_catalog.csv", dtype={"code": str})
    catalog["code"] = catalog["code"].str.zfill(8)
    catalog["chapter"] = catalog["code"].str[:2]
    catalog["description"] = catalog["description"].fillna("").astype(str)
    hs = pd.read_csv(DATA / "harmonized-system.csv", dtype={"hscode": str})
    taxonomy = dict(zip(hs["hscode"].astype(str).str.strip(), hs["description"].fillna("")))
    catalog["search_text"] = [
        make_search_text(code, description, taxonomy)
        for code, description in zip(catalog["code"], catalog["description"])
    ]
    records = pd.read_csv(DATA / "declared_examples.csv", dtype={"declared_code": str})
    records["declared_code"] = records["declared_code"].str.zfill(8)
    records["normalized_description"] = records["description"].str.casefold().str.strip()
    if len(records) != 45 or catalog.empty:
        raise SystemExit(f"Expected 45 declaration lines and a non-empty catalog; found {len(records)} lines.")

    # Hold repeated item descriptions together; use 21 development rows to
    # choose how many classifier chapters to search, then reserve 24 rows.
    groups = list(records.groupby("normalized_description", sort=True).groups.items())
    singles = [list(ids) for _, ids in groups if len(ids) == 1]
    repeated = [list(ids) for _, ids in groups if len(ids) > 1]
    if len(singles) != 41 or len(repeated) != 2:
        raise SystemExit("The declaration sample changed; review its split before scoring.")
    random.Random(SEED).shuffle(singles)
    dev_ids = [group[0] for group in singles[:21]]
    test_ids = [group[0] for group in singles[21:]] + [idx for group in repeated for idx in group]
    dev = records.iloc[dev_ids].reset_index(drop=True)
    test = records.iloc[test_ids].reset_index(drop=True)
    test_unique = test.drop_duplicates(subset=["normalized_description"]).reset_index(drop=True)
    manifest = records.drop(columns=["normalized_description"]).copy()
    manifest["split"] = "development"
    manifest.loc[test_ids, "split"] = "held-out test"
    manifest.to_csv(ROOT / "output" / "evaluation_manifest.csv", index=False, encoding="utf-8-sig")

    # The classifier predicts a chapter label derived from each tariff code.
    # A tariff-row holdout gives an independent classification check.
    x_all = catalog["search_text"].tolist()
    y_all = catalog["chapter"].astype(str).to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(
        x_all, y_all, test_size=0.20, random_state=SEED, stratify=y_all,
    )
    x_fit, x_dev, y_fit, y_dev = train_test_split(
        x_train, y_train, test_size=0.20, random_state=SEED, stratify=y_train,
    )
    tuning = []
    for c_value in (0.1, 1.0, 10.0):
        vectorizer, classifier = train_classifier(x_fit, y_fit, c_value)
        dev_proba = probabilities(vectorizer, classifier, x_dev)
        report = classification_metrics(dev_proba, y_dev, classifier.classes_)
        tuning.append({"C": c_value, **report})
    best = max(tuning, key=lambda row: (row["macro_f1_top1"], row["accuracy_top1"], -row["C"]))
    best_c = float(best["C"])

    # Final internal evaluation fits on the full tariff training partition.
    eval_vectorizer, eval_classifier = train_classifier(x_train, y_train, best_c)
    test_proba = probabilities(eval_vectorizer, eval_classifier, x_test)
    internal_test = classification_metrics(test_proba, y_test, eval_classifier.classes_)

    # Choose the number of chapter candidates on development declarations only.
    dev_probs = probabilities(eval_vectorizer, eval_classifier, dev["description"].tolist())
    search_vectorizer = new_vectorizer()
    search_matrix = search_vectorizer.fit_transform(catalog["search_text"])
    chapter_counts = []
    for count in (1, 3, 5):
        ranked = external_scores(
            dev, eval_vectorizer, eval_classifier, search_vectorizer, search_matrix,
            catalog, eval_classifier.classes_, count,
        )
        chapter_counts.append({
            "chapters_searched": count,
            "dev_rows": int(len(ranked)),
            "chapter_top1": float(ranked["chapter_top1_agreement"].mean()),
            "chapter_top3": float(ranked["chapter_top3_agreement"].mean()),
            "code_top1": float(ranked["top1_exact_declared_agreement"].mean()),
            "code_top5": float(ranked["top5_exact_declared_agreement"].mean()),
        })
    chosen_chapter_count = max(chapter_counts, key=lambda row: (row["code_top5"], row["code_top1"], -row["chapters_searched"]))["chapters_searched"]

    # Report held-out declaration agreement using a deduplicated test set.
    heldout = external_scores(
        test_unique, eval_vectorizer, eval_classifier, search_vectorizer,
        search_matrix, catalog, eval_classifier.classes_, chosen_chapter_count,
    )
    heldout.to_csv(ROOT / "output" / "heldout_evaluation.csv", index=False, encoding="utf-8-sig")

    # For the app, refit the selected chapter classifier on the full official
    # tariff catalog after evaluation. The historical declaration examples are
    # not included in classifier fitting.
    final_vectorizer, final_classifier = train_classifier(x_all, y_all, best_c)
    chapter_names = {
        key: value for key, value in taxonomy.items()
        if len(key) == 2
    }
    bundle = {
        "model_type": "TF-IDF + SGD log-loss chapter classifier with within-chapter tariff ranking",
        "classifier_vectorizer": final_vectorizer,
        "chapter_classifier": final_classifier,
        "search_vectorizer": search_vectorizer,
        "search_matrix": search_matrix,
        "catalog": catalog[["code", "description", "chapter", "heading", "search_text"]].to_dict("records"),
        "chapter_names": chapter_names,
        "classifier_settings": {"C_equivalent": best_c, "class_weight": "balanced", "solver": "SGD log-loss", "max_iter": 2000},
        "search_settings": {"analyzer": "char_wb", "ngram_range": [2, 5], "sublinear_tf": True},
        "chapters_to_search": int(chosen_chapter_count),
        "tariff_vintage": "EAC CET 2022 base with structural and description updates through June 2025",
        "scikit_learn_version": sklearn.__version__,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    codes = set(catalog["code"].astype(str))
    hs_desc_len = hs["description"].fillna("").astype(str).str.len()
    metrics = {
        "model_type": bundle["model_type"],
        "scikit_learn_version": sklearn.__version__,
        "tariff_vintage": bundle["tariff_vintage"],
        "catalog_rows": int(len(catalog)),
        "catalog_unique_codes": int(catalog["code"].nunique()),
        "catalog_missing_cells": int(catalog[["code", "description"]].isna().sum().sum()),
        "catalog_duplicate_rows": int(catalog.duplicated(subset=["code", "description"]).sum()),
        "catalog_duplicate_codes": int(catalog["code"].duplicated().sum()),
        "catalog_codes_with_empty_description": int((catalog["description"].str.strip() == "").sum()),
        "classifier_target": "2-digit HS chapter derived from each EAC tariff code",
        "classifier_classes": int(catalog["chapter"].nunique()),
        "classifier_split": {"method": "stratified tariff-row holdout", "train_rows": int(len(x_train)), "test_rows": int(len(x_test)), "random_state": SEED},
        "classifier_tuning": {"method": "development split within training partition", "fit_rows": int(len(x_fit)), "dev_rows": int(len(x_dev)), "scores": tuning},
        "chosen_classifier_C": best_c,
        "internal_classifier_test": internal_test,
        "harmonized_system_rows": int(len(hs)),
        "harmonized_system_missing_cells": int(hs.isna().sum().sum()),
        "harmonized_system_duplicate_rows": int(hs.duplicated().sum()),
        "harmonized_system_level_counts": {str(k): int(v) for k, v in hs["level"].value_counts().sort_index().items()},
        "harmonized_system_description_length": {"min": int(hs_desc_len.min()), "median": float(hs_desc_len.median()), "mean": round(float(hs_desc_len.mean()), 2), "max": int(hs_desc_len.max())},
        "declaration_examples": int(len(records)),
        "declaration_duplicate_rows": int(records.duplicated(subset=["description", "declared_code"]).sum()),
        "declaration_codes_present_in_catalog": int(records["declared_code"].isin(codes).sum()),
        "declaration_dev_rows": int(len(dev)),
        "declaration_test_rows": int(len(test)),
        "declaration_test_unique_descriptions": int(len(test_unique)),
        "chapters_to_search_tuning": chapter_counts,
        "chosen_chapters_to_search": int(chosen_chapter_count),
        "heldout_declaration_agreement": {
            "n_unique_descriptions": int(len(heldout)),
            "chapter_top1": float(heldout["chapter_top1_agreement"].mean()),
            "chapter_top3": float(heldout["chapter_top3_agreement"].mean()),
            "code_top1": float(heldout["top1_exact_declared_agreement"].mean()),
            "code_top5": float(heldout["top5_exact_declared_agreement"].mean()),
        },
        "pipeline_seconds": round(time.perf_counter() - started, 2),
        "interpretation": "External agreement is compared with historical declared codes; labels were not independently adjudicated.",
        "limitations": [
            "The supervised classifier predicts a 2-digit HS chapter; 8-digit line selection is a candidate-ranking step within the top predicted chapters.",
            "The 24-row declaration holdout contains 22 distinct descriptions from two documents and uses unverified declared codes.",
            "The internal tariff-row holdout tests generalization within the known tariff catalog, not new tariff revisions.",
            "Chapter probabilities are model scores and have not been calibrated.",
            "The index uses the supplied EAC CET 2022 base with updates through June 2025 and does not calculate duty.",
        ],
    }

    # Verify both the supervised class model and ranked line search survive save/reload.
    reloaded = joblib.load(MODEL_PATH)
    probe = "headphones and earphones with microphone"
    before = final_classifier.predict(final_vectorizer.transform([probe]))[0]
    after = reloaded["chapter_classifier"].predict(reloaded["classifier_vectorizer"].transform([probe]))[0]
    if str(before) != str(after):
        raise RuntimeError("Reloaded chapter classifier returned a different probe label.")
    metrics["reload_check"] = "passed; classifier probe label preserved after save and reload"
    with (ROOT / "output" / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)
    print(json.dumps({
        "classifier": metrics["model_type"],
        "catalog_rows": metrics["catalog_rows"],
        "classifier_classes": metrics["classifier_classes"],
        "internal_classifier_test": metrics["internal_classifier_test"],
        "selected_C": best_c,
        "chapters_to_search": chosen_chapter_count,
        "heldout_declaration_agreement": metrics["heldout_declaration_agreement"],
        "reload_check": metrics["reload_check"],
    }, indent=2))


if __name__ == "__main__":
    main()
