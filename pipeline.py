from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder,OneHotEncoder
import numpy as np
import pandas as pd

class CustomTransformer(BaseEstimator, TransformerMixin):

    def __init__(self):

        self.labels = [
            "very_low",
            "low",
            "medium",
            "high",
            "very_high",
            "extreme"
        ]

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):

        X = X.copy()

        # Fill emp_length missing values
        X["emp_length"] = X["emp_length"].fillna(-1)

        # Income relative to loan amount
        X["income_by_loan"] = (
            X["annual_inc"] / X["loan_amnt"]
        )

        # High utilization + high DTI interaction
        X["util_dti_risk"] = (
            X["revol_util"] * X["dti"]
        )

        # Revolving balance relative to income
        X["revol_bal_to_income"] = (
            X["revol_bal"] / X["annual_inc"]
        )

        # Revolving balance relative to loan amount
        X["revol_bal_to_loan"] = (
            X["revol_bal"] / X["loan_amnt"]
        )

        # Income buckets (annual income in USD)
        income_bins = [0,10000,25000,50000,100000,250000,np.inf]

        X["annual_inc_category"] = pd.cut(
            X["annual_inc"],
            bins=income_bins,
            labels=self.labels,
            include_lowest=True
        )

        # DTI buckets
        dti_bins = [0,5,15,30,50,100,np.inf]

        X["dti_category"] = pd.cut(
            X["dti"],
            bins=dti_bins,
            labels=self.labels,
            include_lowest=True
        )

        return X


# Numeric columns where median makes sense
median_cols = [
    "open_acc",
    "total_acc",
    "revol_util"
]

# Sparse count-type columns
constant_cols = [
    "inq_last_6mths",
    "delinq_2yrs",
    "pub_rec"
]


ordinal_labels = ['very_low', 'low', 'medium', 'high', 'very_high', 'extreme']

preprocess = ColumnTransformer(
    transformers=[
        ("median_imputer",
         SimpleImputer(strategy="median"),
         median_cols),

        ("const_imputer",
         SimpleImputer(strategy="constant", fill_value=0.0),
         constant_cols),

        ("ordinal_encoding",
         OrdinalEncoder(categories=[ordinal_labels, ordinal_labels]),
         ["annual_inc_category", "dti_category"]),  # ← 2 lists for 2 cols

        ("onehot_encoding",
         OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
         ["home_ownership", "verification_status", "purpose"])
    ],
    remainder="passthrough"
)

pipeline = Pipeline([
    ("custom", CustomTransformer()),
    ("preprocess", preprocess)
])



