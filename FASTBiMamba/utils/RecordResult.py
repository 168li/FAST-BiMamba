import numpy as np


def calculate_classification_metrics(all_predictions, all_labels, result_file, n_classes):
    """Compute confusion matrix, per-class and aggregated metrics, print and write to file."""
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)

    confusion_matrix = np.zeros((n_classes, n_classes), dtype=np.int32)
    np.add.at(confusion_matrix, (all_labels, all_predictions), 1)

    n_classes = confusion_matrix.shape[0]
    precision_per_class = np.zeros(n_classes)
    recall_per_class = np.zeros(n_classes)
    f1_per_class = np.zeros(n_classes)
    support_per_class = confusion_matrix.sum(axis=1)

    for i in range(n_classes):
        tp = confusion_matrix[i, i]
        fp = confusion_matrix[:, i].sum() - tp
        fn = confusion_matrix[i, :].sum() - tp
        precision_per_class[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_per_class[i] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision_per_class[i] + recall_per_class[i] > 0:
            f1_per_class[i] = 2 * precision_per_class[i] * recall_per_class[i] / \
                              (precision_per_class[i] + recall_per_class[i])
        else:
            f1_per_class[i] = 0.0

    accuracy = confusion_matrix.trace() / confusion_matrix.sum()
    macro_precision = np.mean(precision_per_class)
    macro_recall = np.mean(recall_per_class)
    macro_f1 = np.mean(f1_per_class)
    weighted_precision = np.average(precision_per_class, weights=support_per_class)
    weighted_recall = np.average(recall_per_class, weights=support_per_class)
    weighted_f1 = np.average(f1_per_class, weights=support_per_class)

    metrics = {
        'accuracy': accuracy,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'support_per_class': support_per_class,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1,
        'confusion_matrix': confusion_matrix
    }

    print(f"\n{'=' * 60}")
    print(f"Test Results:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Macro F1: {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"{'=' * 60}")

    print(f"\nConfusion Matrix:")
    print(metrics['confusion_matrix'])

    result_file.write(f'\n=== Confusion Matrix ===\n')
    result_file.write(f"{metrics['confusion_matrix']}\n")

    result_file.write(f'\n=== Final Results ===\n')
    result_file.write(f'Test Evaluation:\n')
    result_file.write(f'Accuracy: {metrics["accuracy"]:.4f}\n')
    result_file.write(f'Macro Precision: {metrics["macro_precision"]:.4f}\n')
    result_file.write(f'Macro Recall: {metrics["macro_recall"]:.4f}\n')
    result_file.write(f'Macro F1: {metrics["macro_f1"]:.4f}\n')
    result_file.write(f'Weighted F1: {metrics["weighted_f1"]:.4f}\n\n')
