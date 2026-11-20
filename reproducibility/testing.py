from recovar import RepresentationLearningMultipleAutoencoder
from evaluator import Evaluator, CropOffsetFilter
from sklearn.metrics import auc
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

REPRESENTATION_LEARNING_MODEL_CLASS = RepresentationLearningMultipleAutoencoder

# Split.
SPLIT = 0

def _get_evaluator(train_dataset, test_dataset):
    return Evaluator(exp_name=f"exp_{train_dataset}",
                     representation_learning_model_class=REPRESENTATION_LEARNING_MODEL_CLASS,
                     train_dataset=train_dataset,
                     test_dataset=test_dataset,
                     filters=[CropOffsetFilter()],
                     split=SPLIT,
                     report_best_val_score_epoch=True)

def _eval_cross_testing(train_dataset, test_dataset, df_path):
    roc_vectors = _get_evaluator(train_dataset, test_dataset).get_roc_vectors()
    roc_auc = auc(roc_vectors[0]["fpr"], roc_vectors[0]["tpr"])

    scores_df = pd.DataFrame([{"train_dataset": train_dataset,
                               "test_dataset": test_dataset,
                               "roc_auc": roc_auc}])
    scores_df.to_csv(df_path)

def _plot_roc(train_dataset, test_dataset):
    roc_vectors = _get_evaluator(train_dataset, test_dataset).get_roc_vectors()
    roc_auc = auc(roc_vectors[0]["fpr"], roc_vectors[0]["tpr"])
    print(roc_auc)

    # Create a DataFrame for Seaborn
    roc_data = pd.DataFrame({
        'False Positive Rate': roc_vectors[0]["fpr"],
        'True Positive Rate': roc_vectors[0]["tpr"]
    })

    plt.figure(figsize=(8, 6))
    sns.lineplot(data=roc_data, x='False Positive Rate', y='True Positive Rate', label='ROC Curve')

    # Plot random guess line
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Train:{train_dataset} Test:{test_dataset} ROC Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{train_dataset}_on_{test_dataset}_tpr-fpr.png")

_eval_cross_testing("MERGED_fixed", "MERGED_fixed", "/home/ege/recovar/MERGED_test_MERGED_1.csv")
