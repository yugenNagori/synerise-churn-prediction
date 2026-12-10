from sklearn.metrics import average_precision_score
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
# from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
# from sklearn.feature_selection import 
from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd
from argparse import ArgumentParser

TRAIN_DAYS = pd.date_range("2022-08-23", "2022-10-01")
VAL_DAYS = pd.date_range("2022-10-15", "2022-10-28")
TEST_DAYS = pd.date_range("2022-11-11", "2022-11-24")
random_state = 42

def lift(y_true, y_score, k):
    indices = np.argsort(-y_score)[:k]
    precision_at_k = y_true[indices].mean()
    base_rate = y_true.mean()
    if base_rate == 0:
        return np.nan
    return precision_at_k / base_rate


def split_data(dataset):
    day = dataset.index.get_level_values('day')
    train = dataset.loc[day.isin(TRAIN_DAYS)]
    val = dataset.loc[day.isin(VAL_DAYS)]
    test = dataset.loc[day.isin(TEST_DAYS)]
    return train, val, test

def split_xy(frame):
    return frame.drop(columns="churn_14d"), frame["churn_14d"].to_numpy()


def get_model(boosting: bool, params: dict):
    if boosting:
        model = CatBoostClassifier(**params)
    else:
        logreg_params = {
            "solver": "saga",
            "max_iter": 1000,
            "random_state": random_state,
            **params,
        }
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(**logreg_params)),
        ])
    return model


def logreg(X_train, y_train, X_val, y_val, X_test, y_test):
    best_val_ap = -1.0
    best_model = None


    for C in np.linspace(0.1, 0.9, 3):
        for l1_ratio in np.linspace(0.2, 1, 3):
            model = get_model(boosting=False, params={"C": C, "l1_ratio": l1_ratio})
            model.fit(X_train, y_train)

            val_ap = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
            if val_ap > best_val_ap:
                best_val_ap = val_ap
                best_model = model
                print('New best val score:', best_val_ap)
                lgrg= best_model.named_steps["logreg"]
                print(f"Best C={lgrg.C:g}, l1_ratio={lgrg.l1_ratio:g}")

    test_scores = best_model.predict_proba(X_test)[:, 1]
    test_ap_score = average_precision_score(y_test, test_scores)
    top_10_pct = int(np.ceil(len(y_test) * 0.10))
    test_lift_at_10_pct = lift(y_test, test_scores, top_10_pct)

    lgrg = best_model.named_steps["logreg"]
    feature_names = best_model[:-1].get_feature_names_out()
    weights = pd.Series(lgrg.coef_[0], index=feature_names)
    
    print(weights.sort_values(key=abs, ascending=False).head(20))
    print(f"Val Average Precision: {best_val_ap:.4f}")
    print(f"Test Average Precision: {test_ap_score:.4f}")
    print(f"Test Lift@10%: {test_lift_at_10_pct:.4f}")
    
    
def boosting(X_train, y_train, X_val, y_val, X_test, y_test):
    params = {
        "iterations": 1000,
        "depth": 6,
        "learning_rate": 0.1,
        "eval_metric": "PRAUC",
        "random_seed": 42,
        "verbose": 100,
        "task_type": "GPU",
        "devices": "0",
    }
    best_val_ap = -1.0
    best_model = None
    for depth in (4, 6, 8):
        for lr in (0.01, 0.03, 0.1):
            trial_params = params.copy()
            trial_params["depth"] = depth
            trial_params["learning_rate"] = lr

            model = CatBoostClassifier(**trial_params)
            model.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                use_best_model=True,
            )

            val_ap = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
            print(f"depth={depth}, lr={lr}, trees={model.tree_count_}, val AP={val_ap:.4f}")

            if val_ap > best_val_ap:
                best_val_ap = val_ap
                best_model = model

    model = best_model
    model_path = "catboost_best.cbm"
    model.save_model(model_path)
    print(f"Saved CatBoost model to {model_path}")
    val_ap = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
    
    test_scores = model.predict_proba(X_test)[:, 1]
    test_ap_score = average_precision_score(y_test, test_scores)
    top_10_pct = int(np.ceil(len(y_test) * 0.10))
    test_lift_at_10_pct = lift(y_test, test_scores, top_10_pct)
    
    importances = model.get_feature_importance()
    feature_names = model.feature_names_
    
    df_importances = pd.DataFrame({
        'feature':feature_names,
        'importances': importances
    }).sort_values(by='importances', ascending=False)
    
    sample = X_test.sample(n=2000, random_state=random_state)
    values = model.get_feature_importance(Pool(sample), type='ShapValues')
    
    shap_values = pd.DataFrame(values[:, :-1], columns=sample.columns)
    
    print(df_importances)
    print(shap_values.abs().mean().sort_values(ascending=False).head(20))
    
    print(f"Val Average Precision: {val_ap:.4f}")
    print(f"Test Average Precision: {test_ap_score:.4f}")
    print(f"Test Lift@10%: {test_lift_at_10_pct:.4f}")


def tune_boosting(X_train, y_train, X_val, y_val, n_trials=8):
    import optuna

    train_pool = Pool(X_train, label=y_train)
    val_pool = Pool(X_val, label=y_val)

    def objective(trial):
        params = {
            "depth": trial.suggest_int("depth", 6, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        }
        print(f"Trial {trial.number + 1}/{n_trials}, params={params}")
        model = CatBoostClassifier(
            **params,
            iterations=1000,
            eval_metric="PRAUC",
            task_type="GPU",
            devices="0",
            random_seed=random_state,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=50, use_best_model=True)

        val_ap = average_precision_score(y_val, model.predict_proba(val_pool)[:, 1])
        trial.set_user_attr("trees", model.tree_count_)
        print(f"Trees: {model.tree_count_}, val AP: {val_ap:.6f}")
        return val_ap

    sampler = optuna.samplers.TPESampler(seed=random_state, n_startup_trials=3)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial({"depth": 8, "learning_rate": 0.03, "l2_leaf_reg": 3.0})
    study.optimize(objective, n_trials=n_trials)

    print(f"Best params: {study.best_params}")
    print(f"Best trees: {study.best_trial.user_attrs['trees']}")
    print(f"Val Average Precision: {study.best_value:.6f}")


def main():   
    parser = ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--boosting", action="store_true")
    mode.add_argument("--optuna", action="store_true")
    args = parser.parse_args()
    
    dataset = pd.read_parquet('synerise_dataset/dataset.parquet')
    train, val, test = split_data(dataset)
    X_train, y_train = split_xy(train)
    X_val, y_val = split_xy(val)
    if args.optuna:
        tune_boosting(X_train, y_train, X_val, y_val)
        return

    X_test, y_test = split_xy(test)
    
    if args.boosting:
        boosting(X_train, y_train, X_val, y_val, X_test, y_test)
    else:
        logreg(X_train, y_train, X_val, y_val, X_test, y_test)
    
if __name__ == "__main__":
    main()
