from sklearn.metrics import (
    roc_auc_score, 
    precision_recall_curve, 
    auc, 
    f1_score, 
    average_precision_score
)
from sklearn.linear_model import LogisticRegression
# from sklearn.feature_selection import 
from catboost import CatBoostClassifier
import numpy as np
import pandas as pd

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
    day = dataset.index.get_level_value('day')
    train = dataset.loc[day.isin(TRAIN_DAYS)]
    val = dataset.loc[day.isin(VAL_DAYS)]
    test = dataset.loc[day.isin(TEST_DAYS)]
    return train, val, test


def imputation_nans(dataset: pd.DataFrame):
    NotImplementedError


def get_model(boosting: bool, params: dict):
    if boosting:
        model = CatBoostClassifier(

        )
    else:
        model = LogisticRegression(
            penalty="elasticnet",
            random_state=42
        )
    return model


dataset = pd.read_parquet('./dataset')