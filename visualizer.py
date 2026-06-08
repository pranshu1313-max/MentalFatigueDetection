import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_label_distribution(label_counts, save_path='reports/distribution.png'):
    os.makedirs('reports', exist_ok=True)
    labels = list(label_counts.index)
    values = list(label_counts.values)
    colors = ['#4CAF50', '#FFA500', '#FF4C4C']
    fatigue_labels = ['Alert (POSITIVE)', 'Mild Fatigue (NEUTRAL)', 'High Fatigue (NEGATIVE)']

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(fatigue_labels, values, color=colors, width=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 5, str(val),
                ha='center', fontsize=11, fontweight='bold')
    ax.set_title('EEG Brainwave Dataset - Label Distribution', fontsize=13, fontweight='bold')
    ax.set_ylabel('Number of Samples')
    ax.set_ylim(0, max(values) + 80)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path

def plot_feature_importance(model, feature_cols, save_path='reports/feature_importance.png'):
    os.makedirs('reports', exist_ok=True)
    importances = model.feature_importances_
    top_n = 15
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [str(feature_cols[i]) for i in indices]
    top_values = [importances[i] for i in indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top_features[::-1], top_values[::-1], color='#2196F3')
    ax.set_title(f'Top {top_n} Most Important EEG Features', fontsize=13, fontweight='bold')
    ax.set_xlabel('Feature Importance Score')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path

def plot_prediction_result(result, save_path='reports/prediction.png'):
    os.makedirs('reports', exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    ax.add_patch(plt.Rectangle((0.5, 2), 9, 6.5,
                 color=result['color'], alpha=0.15, linewidth=2,
                 edgecolor=result['color']))

    ax.text(5, 7.5, 'EEG Fatigue Detection Result',
            ha='center', fontsize=13, fontweight='bold', color='#333333')
    ax.text(5, 6.2, result['fatigue_state'],
            ha='center', fontsize=22, fontweight='bold', color=result['color'])
    ax.text(5, 5.0, f"Confidence: {result['confidence']}%",
            ha='center', fontsize=12, color='#555555')
    ax.text(5, 3.8, result['recommendation'],
            ha='center', fontsize=11, color='#333333',
            style='italic')
    ax.text(5, 2.8, f"Raw EEG Label: {result['raw_label']}",
            ha='center', fontsize=10, color='#888888')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path

if __name__ == "__main__":
    print("Visualizer ready.")
