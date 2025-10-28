import json
from sklearn.metrics import roc_curve, auc, confusion_matrix, f1_score, accuracy_score
import matplotlib.pyplot as plt
import numpy as np
import pickle


# Defining the function
def get_plots(type, json_file, name):
    if type == "default":
        pattern = [1,1,1,0,0,0]
    elif type == "flipped":
        pattern = [0,0,0,1,1,1]
    else:
        return print(f"""Please provide correct lable for second argument. It could be "default" or "flipped""")
    
    # Loading the file
    # with open(json_file,'r') as file:
    #     Score = json.load(file)
    with open(json_file, "rb") as file:
        Score = pickle.load(file)


    all_score = []
    for i in Score: # Either one of below line will be activated !!!!!!!!!!!!!!!!!!!!
        # avg_score = (Score[i]['content_score'] + Score[i]['structure_score'])/2
        # avg_score = Score[f"{i}"]['cells'][str(name)]['f1']
        avg_score=i['avg']
        # avg_score = Score[i]
        all_score.append(avg_score)

    # Final code here...
    des_array = np.tile(pattern, 50)
    # Example ground truth labels and scores:
    y_true = des_array  # 0: similar, 1: different
    y_scores =np.array(all_score)
    y_scores_min = np.min(y_scores)
    y_scores_max = np.max(y_scores)
    y_scores = (y_scores - y_scores_min)/(y_scores_max-y_scores_min)
   
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)

    # Optionally, compute the Area Under the Curve (AUC)
    roc_auc = auc(fpr, tpr)

    print("FPR:", fpr)
    print("TPR:", tpr)
    print("Thresholds:", thresholds)
    print("AUC:", roc_auc)
    youden_j = tpr - fpr
    # youden_j = np.float32([0.5])
    # Find the index of the maximum J statistic
    optimal_index = np.argmax(youden_j)
    optimal_threshold = thresholds[optimal_index]
    optimal_j = youden_j[optimal_index]

    print("Optimal Threshold:", optimal_threshold)
    print("Maximum Youden's J:", optimal_j)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')  # Diagonal line
    plt.scatter(fpr[optimal_index], tpr[optimal_index], color='red', label='Optimal threshold = %0.2f' % optimal_threshold)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()


    # With pos_label=1 (different), higher scores indicate class 1.
    # Predict 1 if score >= threshold, else 0.
    predictions = np.where(y_scores >= optimal_threshold, 1, 0)


    y_true = des_array
    y_pred = predictions

    # Compute the confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)

    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')

    print(f"Accuracy: {accuracy}, F1: {f1}")


    # Extract TN, FP, FN, TP from the confusion matrix
    TN, FP, FN, TP = cm.ravel()

    # Compute sensitivity (True Positive Rate)
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0

    # Compute specificity (True Negative Rate)
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

    print(f"Sensitivity (TPR): {sensitivity:.2f}")
    print(f"Specificity (TNR): {specificity:.2f}")

    # Visualize the sensitivity and specificity using a bar chart
    metrics = ['Sensitivity', 'Specificity']
    values = [sensitivity, specificity]

    plt.figure(figsize=(8, 6))
    bars = plt.bar(metrics, values, color=['skyblue', 'lightgreen'])
    plt.ylim(0, 1)
    plt.ylabel('Rate')
    plt.title('Sensitivity and Specificity')

    # Annotate the bars with the metric values
    for bar, value in zip(bars, values):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f'{value:.2f}', 
                ha='center', va='bottom', fontweight='bold')

    plt.show()
    return


def _compute_metrics_for_file(kind, pkl_file, is_em = False):
    """Compute metrics (ROC/AUC, threshold, sensitivity/specificity, accuracy, f1)
    for a single metric file and return them without plotting.

    Args:
        kind (str): "default" or "flipped" (controls positive class mapping)
        pkl_file (str): path to the pickled scores file

    Returns:
        dict: {
            'auc': float,
            'threshold': float,
            'sensitivity': float,
            'specificity': float,
            'accuracy': float,
            'f1': float,
        }
    """
    if kind == "default":
        pattern = [1] * 6 + [0] * 6
    elif kind == "flipped":
        pattern = [0] * 6 + [1] * 6
    else:
        raise ValueError('kind must be "default" or "flipped"')

    with open(pkl_file, "rb") as f:
        Score = pickle.load(f)

    all_score = []
    for i in Score:
        avg_score = i['avg']
        all_score.append(avg_score)

    des_array = np.tile(pattern,710)
    y_true = des_array
    y_scores = np.array(all_score)
    y_scores = (y_scores - np.min(y_scores)) / (np.max(y_scores) - np.min(y_scores))

    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    roc_auc = auc(fpr, tpr)
    youden_j = tpr - fpr
    optimal_index = np.argmax(youden_j)
    optimal_threshold = thresholds[optimal_index]

    # With pos_label=1 (different), higher scores indicate class 1.
    # Predict 1 if score >= threshold, else 0.
    predictions = np.where(y_scores >= optimal_threshold, 0, 1)
    if is_em : 
        predictions = np.where(y_scores >= optimal_threshold, 1, 0)
    cm = confusion_matrix(y_true, predictions)
    TN, FP, FN, TP = cm.ravel()

    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    accuracy = accuracy_score(y_true, predictions)
    f1 = f1_score(y_true, predictions, average='weighted')

    return {
        'auc': float(roc_auc),
        'threshold': float(optimal_threshold),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'accuracy': float(accuracy),
        'f1': float(f1),
    }


def plot_sens_across_metrics(metric_files, kind="default", title="Sensitivity by Metric"):
    """Plot one bar chart with sensitivities for multiple metrics.

    Args:
        metric_files (dict): {display_name: pkl_path, ...}
        kind (str): "default" or "flipped"
        title (str): Plot title

    Example:
        plot_sens_across_metrics({
            'EM': 'em.pkl', 'CHRF': 'chrf.pkl', 'ROUGE': 'rouge.pkl', 'BERT': 'bert.pkl'
        }, kind='default')
    """
    names = []
    sens_values = []
    for name, path in metric_files.items():
        m = _compute_metrics_for_file(kind, path)
        names.append(name)
        sens_values.append(m['sensitivity'])

    plt.figure(figsize=(8, 6))
    bars = plt.bar(names, sens_values, color=['#4C78A8', '#F58518', '#54A24B', '#E45756'][: len(names)])
    plt.ylim(0, 1)
    plt.ylabel('Sensitivity (TPR)')
    plt.title(title)

    for bar, value in zip(bars, sens_values):
        y = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, y + 0.02, f'{value:.2f}', ha='center', va='bottom', fontweight='bold')

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_sens_spec_across_metrics(metric_files, kind="default", title="Sensitivity & Specificity by Metric"):
    """Plot one grouped bar chart showing Sensitivity and Specificity per metric.

    Args:
        metric_files (dict): {display_name: pkl_path, ...}
        kind (str): "default" or "flipped"
        title (str): Plot title
    """
    names = []
    sens_values = []
    spec_values = []

    for name, path in metric_files.items():
        m = _compute_metrics_for_file(kind, path)
        names.append(name)
        sens_values.append(m['sensitivity'])
        spec_values.append(m['specificity'])

    x = np.arange(len(names))
    width = 0.35

    plt.figure(figsize=(9, 6))
    bars1 = plt.bar(x - width/2, sens_values, width, label='Sensitivity', color='#4C78A8')
    bars2 = plt.bar(x + width/2, spec_values, width, label='Specificity', color='#F58518')

    plt.ylim(0, 1)
    plt.ylabel('Rate')
    plt.title(title)
    plt.xticks(x, names)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    # annotate
    for bars in (bars1, bars2):
        for bar in bars:
            y = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, y + 0.02, f'{y:.2f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.show()


def plot_sens_spec_scatter(metric_files, kind="default", title="Sensitivity vs Specificity by Metric", annotate=True):
    """Scatter plot of each metric positioned by (Sensitivity, Specificity).

    Args:
        metric_files (dict): {display_name: pkl_path, ...}
        kind (str): "default" or "flipped"
        title (str): Plot title
        annotate (bool): Whether to label points with metric names
    """
    names, sens_values, spec_values = [], [], []
    for name, path in metric_files.items():
        m = _compute_metrics_for_file(kind, path)
        names.append(name)
        sens_values.append(m['sensitivity'])
        spec_values.append(m['specificity'])

    colors = ['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2', '#B279A2']

    plt.figure(figsize=(6.5, 6.5))
    for i, (x, y) in enumerate(zip(sens_values, spec_values)):
        c = colors[i % len(colors)]
        plt.scatter(x, y, s=120, color=c, edgecolor='black', linewidth=0.6, zorder=3)
        if annotate:
            dx = 0.015 if x < 0.9 else -0.015
            dy = 0.015 if y < 0.9 else -0.015
            plt.text(x + dx, y + dy, names[i], fontsize=10, weight='bold')

    # Reference guides
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', alpha=0.3, label='y = x')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel('Sensitivity (TPR)')
    plt.ylabel('Specificity (TNR)')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.show()


def plot_sens_spec_both_views(metric_files, kind="default", title_bar="Sensitivity & Specificity by Metric", title_scatter="Sensitivity vs Specificity", save_path=None):
    """Draw both grouped bars and scatter side-by-side in one figure.

    Args:
        metric_files (dict): {display_name: pkl_path, ...}
        kind (str): "default" or "flipped"
        title_bar (str): Title for the grouped bar chart
        title_scatter (str): Title for the scatter plot
        save_path (str|None): If provided, save the figure to this path
    """
    names, sens_values, spec_values = [], [], []
    for name, path in metric_files.items():
        print(name)
        if 'em' in name or 'hscore' in name or 'tabXEval' in name or 'pscore' in name or 'tabEval' in name or 'QuestEval' in name or 'ours' in name:
            print(f"is_em : {name}")
            is_em = True
        else:
            is_em = False
        if 'ours-patched' in name:
            is_em = False
        if 'QuestEval' in name:
            kind = 'default'
        m = _compute_metrics_for_file(kind, path, is_em)
        names.append(name)
        sens_values.append(m['sensitivity'])
        spec_values.append(m['specificity'])

    # Print sensitivity/specificity for each metric
    print("[Sensitivity/Specificity by Metric] (kind=", kind, ")", sep="")
    for n, s, p in zip(names, sens_values, spec_values):
        print(f"- {n}: sens={s:.4f}, spec={p:.4f}")

    colors = ['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2', '#B279A2']

    x = np.arange(len(names))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

    # Left: grouped bars
    bars1 = ax1.bar(x - width/2, sens_values, width, label='Sensitivity', color=colors[0])
    bars2 = ax1.bar(x + width/2, spec_values, width, label='Specificity', color=colors[1])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel('Rate')
    ax1.set_title(title_bar)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    for bars in (bars1, bars2):
        for bar in bars:
            y = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2.0, y + 0.02, f'{y:.2f}', ha='center', va='bottom', fontweight='bold')

    # Right: scatter (Sensitivity on x, Specificity on y)
    for i, (xv, yv) in enumerate(zip(sens_values, spec_values)):
        c = colors[i % len(colors)]
        ax2.scatter(xv, yv, s=120, color=c, edgecolor='black', linewidth=0.6, zorder=3)
        dx = 0.015 if xv < 0.9 else -0.015
        dy = 0.015 if yv < 0.9 else -0.015
        ax2.text(xv + dx, yv + dy, names[i], fontsize=10, weight='bold')
    ax2.plot([0, 1], [0, 1], linestyle='--', color='gray', alpha=0.3)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('Sensitivity (TPR)')
    ax2.set_ylabel('Specificity (TNR)')
    ax2.set_title(title_scatter)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal', adjustable='box')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()
