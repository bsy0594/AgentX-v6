"""
Stacking Agent — Multi-model stacking ensemble for binary classification.
Input : FilePart (tar.gz) + TextPart("OUTPUT_PATH:/path/to/submission.csv")
Output: STACKING_PATH:/path/to/submission.csv

Internal pipeline:
  1. Load train/test, detect id_col + target_col
  2. Enhanced feature engineering (GroupSize, LogSpend, etc.)
  3. CV-based target encoding for high-cardinality categoricals
  4. 5-fold OOF predictions: XGBoost + LightGBM + GradientBoosting
  5. LogisticRegression meta-learner on stacked OOF features
  6. Optimal threshold search (0.30 – 0.70)
  7. Save submission CSV
"""
import base64
import io
import json
import re
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from a2a.server.tasks import TaskUpdater
from a2a.types import FilePart, FileWithBytes, Message, TaskState
from a2a.utils import get_message_text, new_agent_text_message
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


# ── feature engineering ───────────────────────────────────────────────────────

def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    cabin_deck = None
    if "Cabin" in df.columns:
        cabin = df["Cabin"].astype(str).str.split("/", expand=True)
        cabin_deck = cabin[0].where(cabin[0] != "nan", other="__NA__")
        out["Cabin_Deck"] = cabin_deck
        raw_num = pd.to_numeric(cabin.get(1), errors="coerce")
        out["Cabin_Num"]    = raw_num
        out["CabinNum_bin"] = pd.cut(raw_num, bins=10, labels=False).astype("float")
        out["Cabin_Side"]   = cabin[2].where(cabin[2] != "nan", other="__NA__") if 2 in cabin.columns else "__NA__"
    if "PassengerId" in df.columns:
        grp_series   = df["PassengerId"].astype(str).str.split("_").str[0]
        grp_size     = grp_series.map(grp_series.value_counts())
        out["Group"]     = pd.to_numeric(grp_series, errors="coerce")
        out["GroupSize"] = grp_size.values
        out["IsSolo"]    = (grp_size == 1).astype(int).values
    spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    existing   = [c for c in spend_cols if c in df.columns]
    if existing:
        spend = df[existing].apply(pd.to_numeric, errors="coerce").fillna(0)
        total = spend.sum(axis=1)
        out["TotalSpend"]    = total
        out["AnySpend"]      = (total > 0).astype(int)
        out["LogTotalSpend"] = np.log1p(total)
        grp_size_safe        = out.get("GroupSize", pd.Series(1, index=df.index)).replace(0, 1)
        out["SpendPerPerson"] = total / grp_size_safe
        for c in existing:
            out[c]           = spend[c]
            out[f"Log{c}"]  = np.log1p(spend[c])
    for col in df.columns:
        uniq = set(str(v).lower() for v in df[col].dropna().unique())
        if uniq <= {"true", "false"}:
            out[f"{col}_int"] = df[col].map({"True": 1, "False": 0, True: 1, False: 0}).fillna(-1).astype(int)
    cryo_int = None
    if "CryoSleep" in df.columns:
        cryo_int = df["CryoSleep"].map({"True": 1, "False": 0, True: 1, False: 0}).fillna(0)
        if existing:
            out["CryoSpend_flag"] = ((cryo_int == 1) & (out.get("TotalSpend", pd.Series(0, index=df.index)) > 0)).astype(int)
    # Age interactions
    if "Age" in df.columns:
        age = pd.to_numeric(df["Age"], errors="coerce")
        out["Age_bin"] = pd.cut(age, bins=[0, 12, 18, 35, 60, 200], labels=False).astype("float")
        if cryo_int is not None:
            out["Age_x_Cryo"] = age.fillna(age.median()) * cryo_int
        if existing:
            total_spend = out.get("TotalSpend", pd.Series(0, index=df.index))
            out["Age_x_Spend"] = age.fillna(age.median()) * np.log1p(total_spend)
    # Deck × Destination interaction
    if cabin_deck is not None and "Destination" in df.columns:
        out["Deck_x_Dest"] = cabin_deck.astype(str) + "_" + df["Destination"].astype(str).fillna("__NA__")
    # HomePlanet × Destination interaction
    if "HomePlanet" in df.columns and "Destination" in df.columns:
        out["Home_x_Dest"] = df["HomePlanet"].astype(str).fillna("__NA__") + "_" + df["Destination"].astype(str).fillna("__NA__")
    skip = {"Cabin", "PassengerId", "Name"}
    for c in df.columns:
        if c not in skip and c not in out.columns:
            out[c] = df[c]
    return out


# ── CV-based target encoding ──────────────────────────────────────────────────

def cv_target_encode(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    cat_cols: list[str],
    n_splits: int = 5,
    smoothing: float = 30.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leak-free target encoding with leave-one-fold-out smoothing."""
    global_mean = float(y_train.mean())
    X_tr_enc = X_train.copy()
    X_te_enc = X_test.copy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for col in cat_cols:
        oof_enc = np.full(len(X_train), global_mean, dtype=float)
        te_fold_preds = np.zeros(len(X_test))

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            tr_x = X_train.iloc[tr_idx][col].astype(str)
            tr_y = y_train.iloc[tr_idx]
            val_x = X_train.iloc[val_idx][col].astype(str)

            stats   = tr_y.groupby(tr_x.values).agg(["sum", "count"])
            smooth  = stats["count"] / (stats["count"] + smoothing)
            encoded = smooth * (stats["sum"] / stats["count"]) + (1 - smooth) * global_mean

            oof_enc[val_idx] = val_x.map(encoded).fillna(global_mean).values

            # Accumulate test encoding
            te_x = X_test[col].astype(str)
            te_fold_preds += te_x.map(encoded).fillna(global_mean).values

        te_fold_preds /= n_splits
        X_tr_enc[col] = oof_enc
        X_te_enc[col] = te_fold_preds

    return X_tr_enc, X_te_enc


# ── impute + encode (numeric-only after target encoding) ──────────────────────

def prepare_arrays(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y_tr: pd.Series,
    target_encode_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Impute + ordinal-encode all remaining categoricals, return np arrays."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    num_cols = X_tr.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_tr.columns if c not in num_cols]
    # Already target-encoded → treat as numeric
    for c in target_encode_cols:
        if c in cat_cols:
            cat_cols.remove(c)
            if c not in num_cols:
                num_cols.append(c)

    X_tr = X_tr.assign(**{c: X_tr[c].astype(str) for c in cat_cols})
    X_te = X_te.assign(**{c: X_te[c].astype(str) for c in cat_cols})

    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="__NA__")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), cat_cols))

    from sklearn.compose import ColumnTransformer as CT
    ct = CT(transformers=transformers, remainder="drop")
    Xtr_arr = ct.fit_transform(X_tr)
    Xte_arr = ct.transform(X_te)
    return Xtr_arr, Xte_arr


# ── base model OOF ────────────────────────────────────────────────────────────

def oof_predict(model_cls, model_kwargs, Xtr, ytr, Xte, n_splits=5):
    """Return (oof_proba, test_proba) using StratifiedKFold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_proba = np.zeros(len(Xtr))
    te_proba  = np.zeros(len(Xte))

    for tr_idx, val_idx in skf.split(Xtr, ytr):
        X_tr_f, y_tr_f = Xtr[tr_idx], ytr[tr_idx]
        X_val_f        = Xtr[val_idx]
        X_te_f         = Xte

        mdl = model_cls(**model_kwargs)
        mdl.fit(X_tr_f, y_tr_f)
        oof_proba[val_idx] = mdl.predict_proba(X_val_f)[:, 1]
        te_proba           += mdl.predict_proba(X_te_f)[:, 1]

    te_proba /= n_splits
    return oof_proba, te_proba


# ── Stacking Agent ────────────────────────────────────────────────────────────

class StackingAgent:
    async def run(self, message: Message, updater: TaskUpdater) -> None:
        # ── Parse input ──────────────────────────────────────────────────────
        tar_bytes   = self._extract_tar(message)
        payload     = get_message_text(message) or ""
        output_path = None
        m = re.search(r"OUTPUT_PATH:(.*?)(?:\n|$)", payload)
        if m:
            output_path = Path(m.group(1).strip())

        if not tar_bytes:
            await updater.failed(new_agent_text_message("[Stacking] No data received."))
            return

        await updater.update_status(
            TaskState.working,
            new_agent_text_message("[Stacking] Extracting data and building stacking ensemble..."),
        )

        # ── Extract data ──────────────────────────────────────────────────────
        tmpdir   = Path(tempfile.mkdtemp(prefix="stacking_"))
        data_dir = tmpdir / "data"
        data_dir.mkdir()
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
            tar.extractall(data_dir)

        train_path  = next(data_dir.rglob("train.csv"))
        test_path   = next(data_dir.rglob("test.csv"))
        sample_path = next(data_dir.rglob("sample_submission.csv"), None)

        train  = pd.read_csv(train_path)
        test   = pd.read_csv(test_path)
        if sample_path:
            sample = pd.read_csv(sample_path)
            id_col, target_col = sample.columns[0], sample.columns[1]
        else:
            id_col, target_col = train.columns[0], train.columns[-1]

        ids = test[id_col].reset_index(drop=True)
        y   = train[target_col].copy()

        # Convert bool-like target to int
        if y.dtype == object or str(y.dtype) == "bool":
            y = y.map({"True": 1, "False": 0, True: 1, False: 0}).astype(int)
        else:
            y = y.astype(int)

        print(f"[Stacking] train={train.shape} test={test.shape} target={target_col}")

        # ── Feature engineering ────────────────────────────────────────────────
        tr_feat  = train.drop(columns=[c for c in [id_col, target_col] if c in train.columns])
        te_feat  = test.drop(columns=[c for c in [id_col, target_col] if c in test.columns])
        X_tr_raw = engineer(tr_feat)
        X_te_raw = engineer(te_feat)

        print(f"[Stacking] Features after engineering: {X_tr_raw.shape[1]}")

        # ── CV-based target encoding ───────────────────────────────────────────
        te_cols = [c for c in ["Cabin_Deck", "Cabin_Side", "HomePlanet", "Destination"]
                   if c in X_tr_raw.columns]
        if te_cols:
            await updater.update_status(
                TaskState.working,
                new_agent_text_message(f"[Stacking] Target-encoding: {te_cols}"),
            )
            X_tr_enc, X_te_enc = cv_target_encode(X_tr_raw, y, X_te_raw, te_cols)
        else:
            X_tr_enc, X_te_enc = X_tr_raw.copy(), X_te_raw.copy()
            te_cols = []

        # ── Prepare numeric arrays ─────────────────────────────────────────────
        Xtr_arr, Xte_arr = prepare_arrays(X_tr_enc, X_te_enc, y, te_cols)
        y_arr = y.values

        # ── Base model OOF ─────────────────────────────────────────────────────
        try:
            from xgboost import XGBClassifier
            await updater.update_status(TaskState.working, new_agent_text_message("[Stacking] Fitting XGBoost OOF..."))
            xgb_kwargs = dict(
                n_estimators=500, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7, min_child_weight=3,
                gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
                random_state=42, eval_metric="logloss", verbosity=0,
            )
            xgb_oof, xgb_te = oof_predict(XGBClassifier, xgb_kwargs, Xtr_arr, y_arr, Xte_arr)
            print(f"[Stacking] XGB OOF done")
        except Exception as e:
            print(f"[Stacking] XGBoost failed: {e}")
            xgb_oof, xgb_te = np.full(len(y_arr), 0.5), np.full(len(Xte_arr), 0.5)

        try:
            from lightgbm import LGBMClassifier
            await updater.update_status(TaskState.working, new_agent_text_message("[Stacking] Fitting LightGBM OOF..."))
            lgb_kwargs = dict(
                n_estimators=500, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7, num_leaves=63,
                reg_alpha=0.1, reg_lambda=0.5, min_child_samples=20,
                random_state=42, verbose=-1,
            )
            lgb_oof, lgb_te = oof_predict(LGBMClassifier, lgb_kwargs, Xtr_arr, y_arr, Xte_arr)
            print(f"[Stacking] LGB OOF done")
        except Exception as e:
            print(f"[Stacking] LightGBM failed: {e}")
            lgb_oof, lgb_te = np.full(len(y_arr), 0.5), np.full(len(Xte_arr), 0.5)

        try:
            from sklearn.ensemble import GradientBoostingClassifier
            await updater.update_status(TaskState.working, new_agent_text_message("[Stacking] Fitting GradientBoosting OOF..."))
            gbm_kwargs = dict(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                subsample=0.8, random_state=42,
            )
            gbm_oof, gbm_te = oof_predict(GradientBoostingClassifier, gbm_kwargs, Xtr_arr, y_arr, Xte_arr)
            print(f"[Stacking] GBM OOF done")
        except Exception as e:
            print(f"[Stacking] GBM failed: {e}")
            gbm_oof, gbm_te = np.full(len(y_arr), 0.5), np.full(len(Xte_arr), 0.5)

        try:
            from catboost import CatBoostClassifier
            await updater.update_status(TaskState.working, new_agent_text_message("[Stacking] Fitting CatBoost OOF..."))
            cat_kwargs = dict(
                iterations=500, depth=6, learning_rate=0.05,
                l2_leaf_reg=3, random_seed=42, verbose=0,
            )
            cat_oof, cat_te = oof_predict(CatBoostClassifier, cat_kwargs, Xtr_arr, y_arr, Xte_arr)
            print(f"[Stacking] CatBoost OOF done")
        except Exception as e:
            print(f"[Stacking] CatBoost failed: {e}")
            cat_oof, cat_te = np.full(len(y_arr), 0.5), np.full(len(Xte_arr), 0.5)

        # ── Stack OOF → meta-learner ───────────────────────────────────────────
        await updater.update_status(TaskState.working, new_agent_text_message("[Stacking] Training meta-learner..."))

        S_tr = np.column_stack([xgb_oof, lgb_oof, gbm_oof, cat_oof])
        S_te = np.column_stack([xgb_te,  lgb_te,  gbm_te,  cat_te])

        scaler = StandardScaler()
        S_tr_s = scaler.fit_transform(S_tr)
        S_te_s = scaler.transform(S_te)

        meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        meta.fit(S_tr_s, y_arr)
        meta_proba = meta.predict_proba(S_te_s)[:, 1]

        # ── OOF CV score estimate ──────────────────────────────────────────────
        meta_oof_proba = meta.predict_proba(S_tr_s)[:, 1]
        best_thresh, best_acc = 0.5, 0.0
        for t in np.arange(0.30, 0.71, 0.01):
            acc = (((meta_oof_proba >= t).astype(int)) == y_arr).mean()
            if acc > best_acc:
                best_acc, best_thresh = acc, t

        print(f"[Stacking] OOF meta accuracy: {best_acc:.4f} @ threshold={best_thresh:.2f}")

        # ── Predict with optimal threshold ────────────────────────────────────
        preds_int = (meta_proba >= best_thresh).astype(int)

        # Convert back to original target format
        sample_val = train[target_col].dropna().iloc[0]
        if isinstance(sample_val, bool) or str(sample_val).lower() in ("true", "false"):
            preds_out = preds_int.astype(bool)
        else:
            preds_out = preds_int

        # ── Save submission ────────────────────────────────────────────────────
        if output_path is None:
            output_path = tmpdir / "stacking_submission.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sub = pd.DataFrame({id_col: ids, target_col: preds_out})
        sub.to_csv(output_path, index=False)

        await updater.update_status(
            TaskState.working,
            new_agent_text_message(
                f"[Stacking] Done. OOF acc={best_acc:.4f} thresh={best_thresh:.2f} "
                f"predictions={len(sub)}\n"
                f"STACKING_PATH:{output_path}"
            ),
        )

    def _extract_tar(self, message: Message) -> bytes | None:
        for part in message.parts:
            if isinstance(part.root, FilePart):
                fd = part.root.file
                if isinstance(fd, FileWithBytes):
                    return base64.b64decode(fd.bytes)
        return None
