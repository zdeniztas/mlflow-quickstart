# train.py
import os
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Optional: keep runs inside the repo
# (Comment this out if you’ll use a tracking server later)
mlflow.set_tracking_uri("file://" + os.path.abspath("mlruns"))

mlflow.set_experiment("quickstart")

def main(n_estimators=100, max_depth=5, random_state=42):
    X, y = datasets.load_iris(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )

    with mlflow.start_run(nested=True):
        # log params
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)

        # train
        clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
        )
        clf.fit(X_train, y_train)

        # Evaluate
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)
        acc = accuracy_score(y_test, y_pred)
        ll = log_loss(y_test, y_proba)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("log_loss", ll)

        # Artifact (plot) unchanged...

        # === New: add signature + input_example and use 'name' instead of 'artifact_path' ===
        signature = infer_signature(X_train, clf.predict(X_train))
        input_example = X_train.head(5)

        mlflow.sklearn.log_model(
            sk_model=clf,
            name="model",               # replaces artifact_path
            signature=signature,
            input_example=input_example
        )

        print(f"Run complete. accuracy={acc:.4f} log_loss={ll:.4f}")

if __name__ == "__main__":
    main()
