# ============================================================
#   PulmoBench — XGBoost (GradientBoosting) | SVM | KNN
#   All Graphs in One Clean Figure
# ============================================================

import kagglehub
import os, json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import gaussian_kde

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    confusion_matrix, classification_report, roc_curve, auc
)
import warnings
warnings.filterwarnings('ignore')


# ─── 1. DOWNLOAD DATASET ─────────────────────────────────────────────────────
path = kagglehub.dataset_download("saibhossain/pulmobench")
print("Dataset path:", path)


# ─── 2. LOAD DATA ────────────────────────────────────────────────────────────
def load_jsonl(filepath):
    rows = []
    with open(filepath) as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)

train = load_jsonl(os.path.join(path, "pulmobench_train.jsonl"))
val   = load_jsonl(os.path.join(path, "pulmobench_val.jsonl"))
test  = load_jsonl(os.path.join(path, "pulmobench_test.jsonl"))

df_train = pd.concat([train, val], ignore_index=True)
df_test  = test.copy()


# ─── 3. FEATURE ENGINEERING ──────────────────────────────────────────────────
def engineer_features(df):
    d = df.copy()
    d['sex_enc']   = (d['sex'] == 'male').astype(int)
    d['age_sq']    = d['age'] ** 2
    le = LabelEncoder()
    d['pert_enc']  = le.fit_transform(d['perturbation_type'])
    v = d['vignette'].str.lower()
    d['vlen']       = v.str.len()
    d['hemoptysis'] = v.str.contains('hemoptysis').astype(int)
    d['tobacco']    = v.str.contains('tobacco|smoking|smoker').astype(int)
    d['dyspnea']    = v.str.contains('dyspnea|breathlessness|shortness of breath').astype(int)
    d['cough']      = v.str.contains('cough').astype(int)
    d['fever']      = v.str.contains('fever').astype(int)
    d['chest_pain'] = v.str.contains('chest pain|pleuritic').astype(int)
    d['nodule']     = v.str.contains('nodule|mass|lesion').astype(int)
    d['environ']    = v.str.contains('environmental|asbestos|dust|occupation').astype(int)
    d['immuno']     = v.str.contains('immunocompromised|hiv|transplant').astype(int)
    d['wt_loss']    = v.str.contains('weight loss|cachexia|malaise').astype(int)
    d['fatigue']    = v.str.contains('fatigue|tired').astype(int)
    d['wheezing']   = v.str.contains('wheez|stridor').astype(int)
    d['n_diag']     = d['gold_differential'].apply(lambda x: len(x) if isinstance(x, list) else 1)
    return d

FEATURES = [
    'age', 'sex_enc', 'pert_enc', 'vlen',
    'hemoptysis', 'tobacco', 'dyspnea', 'cough', 'fever',
    'chest_pain', 'nodule', 'environ', 'immuno', 'wt_loss',
    'fatigue', 'wheezing', 'n_diag', 'age_sq'
]

df_train = engineer_features(df_train)
df_test  = engineer_features(df_test)

X_train = df_train[FEATURES].values
y_train = df_train['escalation_required'].astype(int).values
X_test  = df_test[FEATURES].values
y_test  = df_test['escalation_required'].astype(int).values

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ─── 4. TRAIN MODELS ─────────────────────────────────────────────────────────
models = {
    'XGBoost': GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.08,
        max_depth=4, subsample=0.75,
        min_samples_leaf=5, random_state=42
    ),
    'SVM': SVC(kernel='rbf', C=5, gamma='scale', probability=True, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=15, metric='euclidean', weights='distance')
}

results  = {}
cms      = {}
roc_data = {}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]

    results[name] = {
        'Accuracy':  accuracy_score(y_test, y_pred),
        'F1 Score':  f1_score(y_test, y_pred),
        'Recall':    recall_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred)
    }
    cms[name] = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = {'fpr': fpr, 'tpr': tpr, 'auc': auc(fpr, tpr)}

    print(f"\n{name}")
    print(classification_report(y_test, y_pred,
          target_names=['No Escalation', 'Escalation Required']))


# ─── 5. SINGLE CLEAN FIGURE ──────────────────────────────────────────────────
BG   = '#0D1117'
CARD = '#161B22'
TEXT = '#E6EDF3'
GRID = '#21262D'
PAL  = {'XGBoost': '#7B61FF', 'SVM': '#FF6B9D', 'KNN': '#00C9A7'}

NAMES   = list(models.keys())
COLORS  = [PAL[n] for n in NAMES]
METRICS = ['Accuracy', 'F1 Score', 'Recall', 'Precision']

plt.rcParams.update({
    'figure.facecolor': BG,  'axes.facecolor': CARD,
    'text.color': TEXT,      'axes.labelcolor': TEXT,
    'xtick.color': TEXT,     'ytick.color': TEXT,
    'axes.edgecolor': GRID,  'grid.color': GRID,
    'font.family': 'DejaVu Sans'
})

# Layout: 3 rows x 4 cols
# Row 0 : [Grouped metric bars (span 2)] [ROC curve (span 2)]
# Row 1 : [CM XGBoost] [CM SVM] [CM KNN] [Feature Importance]
# Row 2 : [Symptom heatmap (span 2)] [Probability dist (span 2)]

fig = plt.figure(figsize=(22, 18), facecolor=BG)
fig.suptitle('PulmoBench — Escalation Prediction: XGBoost | SVM | KNN',
             fontsize=20, fontweight='bold', color=TEXT, y=0.99)

gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.52, wspace=0.38)

# ── Row 0 Left: Grouped metric bars ──────────────────────────────────────────
ax0 = fig.add_subplot(gs[0, :2])
x, w = np.arange(len(METRICS)), 0.22
for i, (name, color) in enumerate(zip(NAMES, COLORS)):
    vals = [results[name][m] for m in METRICS]
    bars = ax0.bar(x + (i - 1) * w, vals, w, label=name,
                   color=color, alpha=0.88, edgecolor='none')
    for bar, val in zip(bars, vals):
        ax0.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                 f'{val:.2f}', ha='center', va='bottom',
                 fontsize=8, fontweight='bold', color=TEXT)
ax0.set_xticks(x)
ax0.set_xticklabels(METRICS, fontsize=11)
ax0.set_ylim(0, 1.22)
ax0.set_title('Model Metrics', fontsize=13, fontweight='bold', color=TEXT)
ax0.legend(fontsize=10, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
ax0.yaxis.grid(True, alpha=0.2)
ax0.set_axisbelow(True)
ax0.spines[['top', 'right']].set_visible(False)

# ── Row 0 Right: ROC curves ───────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 2:])
for name, color in zip(NAMES, COLORS):
    d = roc_data[name]
    ax1.plot(d['fpr'], d['tpr'], color=color, lw=2.5,
             label=f"{name}  (AUC = {d['auc']:.3f})")
ax1.plot([0, 1], [0, 1], color=GRID, lw=1.5, ls='--', alpha=0.6)
ax1.set_xlim([0, 1]); ax1.set_ylim([0, 1.05])
ax1.set_xlabel('False Positive Rate', fontsize=11)
ax1.set_ylabel('True Positive Rate', fontsize=11)
ax1.set_title('ROC Curves', fontsize=13, fontweight='bold', color=TEXT)
ax1.legend(fontsize=10, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, loc='lower right')
ax1.grid(alpha=0.18)
ax1.spines[['top', 'right']].set_visible(False)

# ── Row 1 Cols 0-2: Confusion matrices ───────────────────────────────────────
CMAPS = {'XGBoost': 'Purples', 'SVM': 'RdPu', 'KNN': 'YlGn'}
for ci, (name, cm) in enumerate(cms.items()):
    ax = fig.add_subplot(gs[1, ci])
    annot = np.array([[f'{v}\n{v/cm.sum()*100:.0f}%' for v in row] for row in cm])
    sns.heatmap(cm, annot=annot, fmt='', cmap=CMAPS[name], ax=ax,
                xticklabels=['No Esc.', 'Escalate'],
                yticklabels=['No Esc.', 'Escalate'],
                linewidths=1.2, linecolor=BG,
                cbar=False,
                annot_kws={'size': 11, 'weight': 'bold'})
    ax.set_title(f'{name}', fontsize=12, fontweight='bold', color=TEXT)
    ax.set_xlabel('Predicted', fontsize=9)
    ax.set_ylabel('Actual', fontsize=9)

# ── Row 1 Col 3: Feature importance ──────────────────────────────────────────
ax_fi = fig.add_subplot(gs[1, 3])
imps        = models['XGBoost'].feature_importances_
feat_labels = [f.replace('_', ' ').title() for f in FEATURES]
idx         = np.argsort(imps)
top_n       = 10
idx_top     = idx[-top_n:]
cmap_fi     = plt.cm.magma(np.linspace(0.35, 0.85, top_n))
ax_fi.barh([feat_labels[i] for i in idx_top],
           [imps[i] for i in idx_top],
           color=cmap_fi, edgecolor='none', height=0.65)
for j, i in enumerate(idx_top):
    ax_fi.text(imps[i] + 0.001, j, f'{imps[i]:.3f}', va='center', fontsize=8, color=TEXT)
ax_fi.set_title('XGBoost\nTop Features', fontsize=12, fontweight='bold', color=TEXT)
ax_fi.set_xlabel('Importance', fontsize=9)
ax_fi.xaxis.grid(True, alpha=0.2)
ax_fi.set_axisbelow(True)
ax_fi.spines[['top', 'right']].set_visible(False)

# ── Row 2 Left: Symptom heatmap ───────────────────────────────────────────────
symptom_cols   = ['hemoptysis', 'tobacco', 'dyspnea', 'cough', 'fever',
                  'chest_pain', 'nodule', 'environ', 'immuno', 'wt_loss']
symptom_labels = [s.replace('_', ' ').title() for s in symptom_cols]

ax_h = fig.add_subplot(gs[2, :2])
df_all    = pd.concat([df_train, df_test], ignore_index=True)
heat_data = []
for esc in [0, 1]:
    sub = df_all[df_all['escalation_required'] == esc]
    heat_data.append([sub[c].mean() for c in symptom_cols])
heat_df = pd.DataFrame(heat_data,
                       columns=symptom_labels,
                       index=['No Escalation', 'Escalation Required'])
sns.heatmap(heat_df, annot=True, fmt='.2f', cmap='RdPu', ax=ax_h,
            linewidths=0.5, linecolor=BG,
            cbar_kws={'shrink': 0.6},
            annot_kws={'size': 10, 'weight': 'bold'})
ax_h.set_title('Symptom Prevalence by Escalation Status',
               fontsize=13, fontweight='bold', color=TEXT)
ax_h.set_xticklabels(ax_h.get_xticklabels(), rotation=35, ha='right', fontsize=9)

# ── Row 2 Right: Predicted probability distribution ───────────────────────────
ax_pd = fig.add_subplot(gs[2, 2:])
probs = models['XGBoost'].predict_proba(X_test_sc)[:, 1]
for esc, color, label in [(0, '#00C9A7', 'No Escalation'), (1, '#FF6B9D', 'Escalation Required')]:
    mask = y_test == esc
    ax_pd.hist(probs[mask], bins=25, alpha=0.6, label=label, color=color, edgecolor='none')
ax_pd.axvline(0.5, color='white', lw=1.5, ls='--', alpha=0.7, label='Threshold = 0.5')
ax_pd.set_title('XGBoost Predicted Probabilities', fontsize=13, fontweight='bold', color=TEXT)
ax_pd.set_xlabel('P(Escalation Required)', fontsize=11)
ax_pd.set_ylabel('Count', fontsize=11)
ax_pd.legend(fontsize=10, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
ax_pd.yaxis.grid(True, alpha=0.2)
ax_pd.set_axisbelow(True)
ax_pd.spines[['top', 'right']].set_visible(False)

plt.savefig('pulmobench_results.png', dpi=160, bbox_inches='tight', facecolor=BG)
plt.show()
print("\n✅ pulmobench_results.png saved")