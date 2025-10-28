import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

def main():
    df = pd.read_csv("graduation_dataset.csv")
    X = df.drop(columns=["Lulus","ID"]); y = df["Lulus"]
    X_enc = pd.get_dummies(X, columns=["Gender","Beasiswa"], drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(X_enc, y, test_size=0.3, random_state=42, stratify=y)

    models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))]),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=4)
    }

    os.makedirs("assets", exist_ok=True)
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)
        rows.append({"Model": name, "Accuracy": round(acc,4), "Precision": round(float(precision),4), "Recall": round(float(recall),4), "F1": round(float(f1),4)})

        cmx = confusion_matrix(y_test, y_pred, labels=[0,1])
        disp = ConfusionMatrixDisplay(confusion_matrix=cmx, display_labels=[0,1])
        fig_cm, ax_cm = plt.subplots()
        disp.plot(ax=ax_cm, colorbar=False)
        ax_cm.set_title(f"Confusion Matrix - {name}")
        fig_cm.tight_layout()
        fig_cm.savefig(os.path.join("assets", f"cm_{name.replace(' ','_')}_two.png"), dpi=160)
        plt.close(fig_cm)

        # ROC
        y_score = None
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:,1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        if y_score is not None:
            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = auc(fpr, tpr)
            fig_roc, ax_roc = plt.subplots()
            ax_roc.plot(fpr, tpr, label=f"AUC={roc_auc:.2f}")
            ax_roc.plot([0,1],[0,1], linestyle=":")
            ax_roc.set_title(f"ROC Curve - {name}")
            ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
            ax_roc.legend(loc="lower right")
            fig_roc.tight_layout(); fig_roc.savefig(os.path.join("assets", f"roc_{name.replace(' ','_')}_two.png"), dpi=160); plt.close(fig_roc)

    pd.DataFrame(rows).sort_values("Accuracy", ascending=False).to_csv("metrics_summary_two.csv", index=False)
    print("Saved metrics_summary_two.csv and plots in assets/.")

if __name__ == "__main__":
    main()
