import shap
import numpy as np


def explain_instance(model, raw_df, feature_names_out):
    pre = model.named_steps["pre"]
    clf = model.named_steps["clf"]

    X_trans = pre.transform(raw_df)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_trans)

    # --- Normalize to a 1-D vector of length n_features ---
    sv = np.asarray(shap_values)

    # Case A: 3-D (n_samples, n_features, n_classes) -> pick class 1
    if sv.ndim == 3:
        # shape could be (1, n_features, 2) or (2, n_samples, n_features)
        if sv.shape[0] == 1 and sv.shape[2] == 2:
            sv = sv[0, :, 1]
        elif sv.shape[0] == 2:
            sv = sv[1, 0]
        else:
            sv = sv[0, :, -1]

    # Case B: list of 2 arrays -> [class0, class1]
    elif isinstance(shap_values, list):
        sv = np.asarray(shap_values[1])[0]

    # Case C: 2-D (n_samples, n_features) -> already class 1
    elif sv.ndim == 2:
        sv = sv[0]

    # Final flatten (handles any stray nested arrays)
    sv = np.asarray(sv).flatten()
    sv = np.nan_to_num(sv, nan=0.0, posinf=0.0, neginf=0.0)

    # Match length of feature names (defensive)
    n = min(len(feature_names_out), len(sv))
    pairs = list(zip(feature_names_out[:n], sv[:n]))

    pairs = sorted(pairs, key=lambda x: abs(float(x[1])), reverse=True)

    return [
        {"feature": str(f), "impact": round(float(v), 4)}
        for f, v in pairs[:8]
    ]