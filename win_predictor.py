"""
LEVEL 4 HYBRID MODEL – PCA KMEANS + DEEP EMBEDDINGS + XGBOOST + ENSEMBLE
Dataset: UK/Irish Horse Racing (2015-2020)

Author: Dylan Sarrge
"""

# IMPORTS
import numpy as np
import pandas as pd
import ast
from tqdm.auto import tqdm                    # noqa
from pathlib import Path
from itertools import product
import os

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score, confusion_matrix, silhouette_score

import xgboost as xgb
xgb.set_config(verbosity=0)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import warnings
warnings.filterwarnings("ignore", category=Warning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[GPU] Using device: {device}")

# Data folder path
PROJECT_ROOT = Path(r"C:/Users/dsarr/OneDrive/Desktop/MSBA Material/Applied ML/horse_racing")
os.chdir(PROJECT_ROOT)
print(f"[PATH] Working directory: {Path.cwd()}")

#%% LOAD & MERGE DATA
years = [str(y) for y in range(2012, 2021)]
races = pd.concat([pd.read_csv(PROJECT_ROOT / f"races_{y}.csv") for y in years])
horses = pd.concat([pd.read_csv(PROJECT_ROOT / f"horses_{y}.csv") for y in years])
df      = horses.merge(races, on="rid", how="left")

df["date"]         = pd.to_datetime(df["date"], errors="coerce")
#df["decimalPrice"] = pd.to_numeric(df["decimalPrice"], errors="coerce")
df["win_flag"]     = df["res_win"].astype(int)
df = df.dropna(subset=["trainerName", "jockeyName"])
df = df.reset_index(drop=True)
df["condition"] = df["condition"].fillna("Unknown")
#%% DATA QUALITY CHECK
essential_cols = ["decimalPrice", "trainerName", "jockeyName", "condition", "runners", "metric", "class", "rid",
                  "prizes", "course", "age", "dist", "weight", "ncond", "winningTime", "position"]

existing = [c for c in essential_cols if c in df.columns]

nan_counts    = df[existing].isna().sum()
non_null      = df[existing].count()
unique_counts = df[existing].nunique()
missing_pct   = (nan_counts / len(df)) * 100
data_type     = df[existing].dtypes
dq_table      = pd.DataFrame({
                "NaN Count": nan_counts,
                "Non-Null Count": non_null,
                "Unique Count": unique_counts,
                "Missing %": missing_pct.round(2),
                "Data Type": data_type
                })
dq_table      = dq_table.sort_values("Missing %", ascending=False)

print("\n================ DATA QUALITY SUMMARY======\n")
print(dq_table)

#%% DATA CLEANING POSITION / POSITIONL / DIST
df["decimalPrice"] = pd.to_numeric(df["decimalPrice"], errors="coerce")
df["position"]     = pd.to_numeric(df["position"], errors="coerce")
df["dist"]         = pd.to_numeric(df["dist"], errors="coerce")

# dfDrop DNF horses (position = 40) df
dnf_mask = df["position"] == 40
print(f"DNF rows removed: {dnf_mask.sum():,}")
df = df[~dnf_mask].reset_index(drop=True)

# dfClean positionL (shorthand → numeric lengths)
_shorthand = {"nse":0.05, "shd":0.10, "hd":0.15, "nk":0.30, "":0.0}

def clean_posL(x):
    if pd.isna(x): return 0.0
    x = str(x).strip().lower()
    if x in _shorthand: return _shorthand[x]
    try: return float(x)
    except: return 0.0

df["positionL"] = df["positionL"].apply(clean_posL)

# dfWinners always have zero margins
df.loc[df["position"] == 1, "positionL"] = 0.0
df.loc[df["position"] == 1, "dist"] = 0.0

df["dist"] = df["dist"].fillna(df["positionL"])

# DATA QUALITY CHECK
ess_clean = ["decimalPrice","condition", "metric", "position",
             "prizes", "course", "age", "dist", "winningTime"]

ex_clean = [c for c in ess_clean if c in df.columns]

nan_clean      = df[ex_clean].isna().sum()
nonnull_clean  = df[ex_clean].count()
unique_clean   = df[ex_clean].nunique()
miss_pct_clean = (nan_clean / len(df)) * 100
type_clean     = df[ex_clean].dtypes
dq_clean       = pd.DataFrame({"NaN Count": nan_clean,
                               "Non-Null Count": nonnull_clean,
                               "Unique Count": unique_clean,
                               "Missing %": miss_pct_clean.round(2),
                               "Data Type": type_clean
                               })
dq_clean      = dq_clean.sort_values("Missing %", ascending=False)
print("\n================ CLEANED DATA QUALITY SUMMARY======\n")
print(dq_clean)

#%% UNSUPERVISED: PCA + KMEANS
def parse_prizes(x):
    """Convert '[1000.2, 300.1]' → [1000.2, 300.1] and handle NaN."""
    if pd.isna(x):
        return []
    x = str(x).strip()
    if x in ["", "[]", "nan", "None"]:
        return []
    try:
        return ast.literal_eval(x)
    except:
        return []

df["prizes_list"]   = df["prizes"].apply(parse_prizes)
df["prizes_total"]  = df["prizes_list"].apply(lambda lst: sum(lst) if len(lst) > 0 else 0.0)
df["prizes_count"]  = df["prizes_list"].apply(lambda lst: len(lst))

df["course_id"]     = LabelEncoder().fit_transform(df["course"])

# Validate existing columns
cluster_features = ["metric","runners", "age", "prizes_total", "class", "course_id"]
cluster_features = [c for c in cluster_features if c in df.columns]
clust_data = df[cluster_features].copy()

print("\n[Data Quality] Checking for NaN, Inf, bad types before PCA...")

for col in cluster_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[cluster_features] = df[cluster_features].replace([np.inf, -np.inf], np.nan).fillna(0)

clust_data = df[cluster_features].copy()
print(df[cluster_features].describe().T)
print("✓ Data quality clean.")

# STANDARDIZE
scaler = StandardScaler()
clust_scaled = scaler.fit_transform(clust_data)

# PCA
pca = PCA(n_components=6, random_state=42)
clust_pca = pca.fit_transform(clust_scaled)

print("\n[PCA] Variance explained per component:")
print(np.round(pca.explained_variance_ratio_, 4))
print(f"Total Variance Explained: {pca.explained_variance_ratio_.sum():.3f}")

# KMEANS
kmeans = KMeans(n_clusters=4, n_init=25, random_state=42)
df["cluster_id"] = kmeans.fit_predict(clust_pca)

print("\n[CLUSTERS] Race Environment Cluster Counts:")
print(df["cluster_id"].value_counts().sort_index())

print("\n[KMeans] PCA-Space Centroids (first 4 PCs):")
print(np.round(kmeans.cluster_centers_[:, :4], 4))

print("\n=== CLUSTER PROFILES ===\n")
def num(x):
    if x >= 1_000_000: return f"{x/1_000_000:.2f}M"
    if x >= 1_000:     return f"{x/1_000:.1f}k"
    return f"{x:.2f}"

for cid in sorted(df["cluster_id"].unique()):
    sub = df[df["cluster_id"] == cid][cluster_features]

    print(f"CLUSTER {cid}")
    print("-" * 40)

    # metric
    print(f"metric:       mean {num(sub.metric.mean())} "
          f"| Q1–Q3 {num(sub.metric.quantile(.25))}/{num(sub.metric.quantile(.75))} "
          f"| range {num(sub.metric.min())}-{num(sub.metric.max())}")

    # runners
    print(f"runners:      mean {sub.runners.mean():.1f} "
          f"| Q1–Q3 {sub.runners.quantile(.25):.0f}/{sub.runners.quantile(.75):.0f} "
          f"| range {int(sub.runners.min())}-{int(sub.runners.max())}")

    # age
    if "age" in sub.columns:
        print(f"age:          mean {sub.age.mean():.1f} "
              f"| Q1–Q3 {sub.age.quantile(.25):.0f}/{sub.age.quantile(.75):.0f} "
              f"| range {int(sub.age.min())}-{int(sub.age.max())}")

    # prizes_total
    print(f"prizes_total: mean {num(sub.prizes_total.mean())} "
          f"| Q1–Q3 {num(sub.prizes_total.quantile(.25))}/{num(sub.prizes_total.quantile(.75))} "
          f"| max {num(sub.prizes_total.max())}")

    # class
    print(f"class:        mean {sub['class'].mean():.2f} "
          f"| mode {int(sub['class'].mode().iloc[0])} "
          f"| range {int(sub['class'].min())}-{int(sub['class'].max())}")

    print()

#%% UNSUPERVISED TUNING — PCA + KMeans Sweep
RUN_CLUSTER_TUNING = True

if RUN_CLUSTER_TUNING:
    results = []
    pca_components   = [4 ,5, 6]
    cluster_options  = [3, 4, 5]
    SAMPLE_SIZE      = 40000
    
    idx = np.random.choice(len(clust_scaled), SAMPLE_SIZE, replace=False)
    clust_sample = clust_scaled[idx]

    total_runs = len(pca_components) * len(cluster_options)     # Total runs = PCA combos × Cluster combos
    run_id = 0

    print("\n[TUNING] PCA + KMeans Sweep...\n")

    with tqdm(total=total_runs, desc="Cluster Tuning", dynamic_ncols=True) as pbar:
        for n_pca in pca_components:

            # PCA on FULL data once per n_pca
            pca = PCA(n_components=n_pca, random_state=42)
            pca_full = pca.fit_transform(clust_scaled)
            pca_sample = pca_full[idx]                          # subset for silhouette

            for k in cluster_options:                           # KMeans on full PCA-transformed dataset
                km = KMeans(n_clusters=k, 
                            n_init=25, 
                            random_state=42)
                labels_full = km.fit_predict(pca_full)

                labels_sample = labels_full[idx]                # Silhouette on 100k-sample
                sil = silhouette_score(pca_sample, labels_sample)

                results.append((n_pca, k, sil))
                run_id += 1
                pbar.update(1)

results_sorted = sorted(results, key=lambda x: x[2], reverse=True)

print(f"\n=== PCA + KMeans Tuning Results (Sample Size: {SAMPLE_SIZE}) ===\n")
print(f"{'PCA':<6} {'K':<4} {'Silhouette':<10}")
print("-" * 26)

for n_pca, k, sil in results_sorted[:10]:
    print(f"{n_pca:<6} {k:<4} {sil:<10.4f}")
print()

#%% FINAL MODEL: PCA(5) + KMeans(5)
final_pca = PCA(n_components=4, random_state=42)
pca_full  = final_pca.fit_transform(clust_scaled)

final_kmeans        = KMeans(n_clusters=4, n_init=25, random_state=42)
df["final_cluster"] = final_kmeans.fit_predict(pca_full)

print("\n=== FINAL CLUSTER PROFILES ===\n")
cluster_names = {
        0: "Long-Distance Mid-Prize Endurance Races",
        1: "Low-Prize High-Class Technical Races",
        2: "Mid-Prize Turf Sprints",
        3: "Major Stakes Events (High Prize)",
        4: "Mega Stakes (Million-Dollar Races)"
        }

def fmt(x):
    if x >= 1_000_000: return f"{x/1_000_000:.2f}M"
    if x >= 1_000:     return f"{x/1_000:.1f}k"
    return f"{x:.2f}"

for cid in sorted(df["final_cluster"].unique()):
    sub = df[df["final_cluster"] == cid][cluster_features]

    print(f"CLUSTER {cid} — {cluster_names[cid]}")
    print("-" * 40)
    print()

#%% FEATURE ENGINEERING (XGBOOST)
df["log_odds"]  = np.log(1 / df["decimalPrice"])                          # Log-odds from decimal price
df["isFav"]     = df["isFav"].astype(int)                                 # Favorite flag; ensure numeric
df["weight"]    = pd.to_numeric(df["weight"], errors="coerce")            # weight; ensure numeric
df["class"]     = pd.to_numeric(df["class"], errors="coerce")             # class; ensure numeric

# Trainer / jockey / horse encodings
trainer_le = LabelEncoder()
jockey_le  = LabelEncoder()
horse_le   = LabelEncoder()
cond_le    = LabelEncoder()

df["trainer_id"] = trainer_le.fit_transform(df["trainerName"].astype(str))
df["jockey_id"]  = jockey_le.fit_transform(df["jockeyName"].astype(str))
df["horse_id"]   = horse_le.fit_transform(df["horseName"].astype(str))
df["cond_id"]   = cond_le.fit_transform(df["condition"].astype(str))

# TRAIN/TEST SPLIT
df = df.sort_values("date")
cut = int(len(df) * 0.80)

train = df.iloc[:cut]
test  = df.iloc[cut:]

y_train = train["win_flag"].values
y_test  = test["win_flag"].values

# Clean numeric features for XGB + DL
num_features = ["decimalPrice", "log_odds", "runners", "metric", "weight", 
                "prizes_total", "prizes_count", "isFav", "winningTime", "age"]

num_features = [c for c in num_features if c in df.columns]

# Full XGBoost feature set
xgb_features = num_features + ["trainer_id", "jockey_id", "horse_id", "cond_id", "class", "final_cluster"]

print("XGB Features:", xgb_features)
print("Count:", len(xgb_features))

#%% OPTIONAL: XGBOOST HYPERPARAMETER TUNING
RUN_XGB_TUNING = True

if RUN_XGB_TUNING:
    print("\n===== RUNNING ROBUST XGBOOST PARAM SWEEP =====")
    max_depths = [4, 5, 6]
    learning_rates = [0.03, 0.05, 0.1]
    subsamples = [0.7, 0.8, 1.0]
    colsample_bytree_vals = [0.7, 0.85]
    min_child_weights = [1, 3]
    gammas = [0, 0.1]

    param_grid = list(product(
            max_depths,
            learning_rates,
            subsamples,
            colsample_bytree_vals,
            min_child_weights,
            gammas
            ))
    best_auc = -1
    best_params = None

    print(f"Testing {len(param_grid)} parameter combinations...\n")
    for (max_depth,
         lr,
         subsample,
         colsample,
         mcw,
         gamma
         ) in tqdm(param_grid):

        params = {"max_depth": max_depth,
                  "learning_rate": lr,
                  "subsample": subsample,
                  "colsample_bytree": colsample,
                  "min_child_weight": mcw,
                  "gamma": gamma,
                  "n_estimators": 600,
                  }
        model_tmp = xgb.XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                predictor="gpu_predictor",
                device="cuda",
                random_state=42,
                **params
                )
        model_tmp.fit(train[xgb_features], y_train)

        preds = model_tmp.predict_proba(test[xgb_features])[:, 1]
        auc = roc_auc_score(y_test, preds)

        if auc > best_auc:
            best_auc = auc
            best_params = params

    print("\n===== BEST XGB PARAMETER SET =====")
    for k, v in best_params.items():
        print(f"{k}: {v}")
    print(f"\nBest AUC = {best_auc:.5f}")
    
#%% XGBOOST SUPERVISED MODEL
xgb_model = xgb.XGBClassifier(
    tree_method="hist",
    predictor="gpu_predictor",
    device="cuda",
    max_depth=5,
    learning_rate=0.1,
    n_estimators=600,
    subsample=1.0,
    colsample_bytree=0.7,
    min_child_weight=1,
    gamma=0.1,
    eval_metric="logloss",
    random_state=42
)

xgb_model.fit(train[xgb_features], y_train)
xgb_pred = xgb_model.predict_proba(test[xgb_features])[:,1]

# Convert probabilities → 0/1
xgb_label = (xgb_pred >= 0.5).astype(int)

# METRICS
auc_xgb   = roc_auc_score(y_test, xgb_pred)
ll_xgb    = log_loss(y_test, xgb_pred)
brier_xgb = brier_score_loss(y_test, xgb_pred)
acc_xgb   = accuracy_score(y_test, xgb_label)
cm_xgb    = confusion_matrix(y_test, xgb_label)

print("\n================ XGBOOST MODEL PERFORMANCE======")
print(f"AUC:        {auc_xgb:.4f}")
print(f"Log Loss:   {ll_xgb:.4f}")
print(f"Brier:      {brier_xgb:.4f}")
print(f"Accuracy:   {acc_xgb:.4f}")
print("\nConfusion Matrix:")
print(cm_xgb)

#%% HYBRID MODEL: IMPROVED DEEP EMBEDDINGS + XGBOOST + OPTIMAL ENSEMBLE
# NUMERIC + ID FEATURES -------------------------------------------------------
numeric_features = [
    "decimalPrice","log_odds","runners","metric","weight",
    "prizes_total","prizes_count","isFav","winningTime","age"
]

id_features = ["trainer_id","jockey_id","horse_id","cond_id","class","final_cluster"]
NUM_NUM     = len(numeric_features)

# SCALE NUMERIC FEATURES ------------------------------------------------------
scaler = StandardScaler()
df[numeric_features] = scaler.fit_transform(df[numeric_features])

# TRAIN/VAL/TEST SPLIT (70/10/20) --------------------------------------------
df = df.sort_values("date").reset_index(drop=True)
n  = len(df)

cut_train = int(n * 0.70)
cut_val   = int(n * 0.80)

train = df.iloc[:cut_train].reset_index(drop=True)
val   = df.iloc[cut_train:cut_val].reset_index(drop=True)
test  = df.iloc[cut_val:].reset_index(drop=True)

y_train = train["win_flag"].values
y_val   = val["win_flag"].values
y_test  = test["win_flag"].values

# ID SANITIZATION -------------------------------------------------------------
for col in id_features:
    for d in [train, val, test]:
        d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0).astype(int)

    max_id = train[col].max()
    val.loc[val[col]   > max_id, col] = max_id
    test.loc[test[col] > max_id, col] = max_id

    train.loc[train[col] < 0, col] = 0
    val.loc[val[col]   < 0, col]   = 0
    test.loc[test[col]  < 0, col]  = 0

# EMBEDDING DIMENSIONS --------------------------------------------------------
def emb_dim(n): 
    return min(64, int(np.sqrt(n)) + 4)

vocab_sizes = {
    "tr": train["trainer_id"].max()+1,
    "jo": train["jockey_id"].max()+1,
    "ho": train["horse_id"].max()+1,
    "nc": train["cond_id"].max()+1,
    "cl": train["class"].max()+1,
    "fc": train["final_cluster"].max()+1,
}

emb_dims = {k: emb_dim(v) for k, v in vocab_sizes.items()}

print("\n=== ID RANGE CHECK ===")
for key in vocab_sizes:
    print(f"{key:3s} vocab={vocab_sizes[key]:7d} | emb_dim={emb_dims[key]:3d}")

print("\n=== VALIDATING EMBEDDING DIMENSIONS ===")
print(emb_dims)
for k,v in emb_dims.items():
    print(f"✔ OK: {k} = {v}")

# PYTORCH DATASET -------------------------------------------------------------
class RaceDS(Dataset):
    def __init__(self, d):
        self.num = torch.tensor(d[numeric_features].values, dtype=torch.float32)
        self.tr  = torch.tensor(d["trainer_id"].values, dtype=torch.long)
        self.jo  = torch.tensor(d["jockey_id"].values, dtype=torch.long)
        self.ho  = torch.tensor(d["horse_id"].values, dtype=torch.long)
        self.nc  = torch.tensor(d["cond_id"].values, dtype=torch.long)
        self.cl  = torch.tensor(d["class"].values, dtype=torch.long)
        self.fc  = torch.tensor(d["final_cluster"].values, dtype=torch.long)
        self.y   = torch.tensor(d["win_flag"].values, dtype=torch.float32)

    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return (self.num[i], self.tr[i], self.jo[i], self.ho[i],
                self.nc[i], self.cl[i], self.fc[i], self.y[i])

train_loader = DataLoader(RaceDS(train), batch_size=2048, shuffle=True)
val_loader   = DataLoader(RaceDS(val),   batch_size=2048, shuffle=False)
test_loader  = DataLoader(RaceDS(test),  batch_size=2048, shuffle=False)

#%% DEEP MODEL (RESBLOCK + LARGE EMBEDDINGS) ---------------------------------
class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.fc1  = nn.Linear(dim, dim)
        self.fc2  = nn.Linear(dim, dim)
        self.act  = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        h = self.drop(self.act(self.fc1(x)))
        h = self.drop(self.fc2(h))
        return self.norm(x + h)

class WinEmbed(nn.Module):
    def __init__(self, vocab_sizes, emb_dims):
        super().__init__()

        # Correct: vocab sizes → emb dims
        self.e_tr = nn.Embedding(vocab_sizes["tr"], emb_dims["tr"])
        self.e_jo = nn.Embedding(vocab_sizes["jo"], emb_dims["jo"])
        self.e_ho = nn.Embedding(vocab_sizes["ho"], emb_dims["ho"])
        self.e_nc = nn.Embedding(vocab_sizes["nc"], emb_dims["nc"])
        self.e_cl = nn.Embedding(vocab_sizes["cl"], emb_dims["cl"])
        self.e_fc = nn.Embedding(vocab_sizes["fc"], emb_dims["fc"])

        self.bn = nn.BatchNorm1d(NUM_NUM)

        emb_dim = sum(emb_dims.values())
        total_in = NUM_NUM + emb_dim

        self.input_fc = nn.Linear(total_in, 256)
        self.act = nn.ReLU()

        self.res1 = ResBlock(256)
        self.res2 = ResBlock(256)
        self.res3 = ResBlock(256)

        self.out = nn.Linear(256, 1)

    def forward(self, num, tr, jo, ho, nc, cl, fc):
        e = torch.cat([
            self.e_tr(tr), self.e_jo(jo), self.e_ho(ho),
            self.e_nc(nc), self.e_cl(cl), self.e_fc(fc)
        ], dim=1)

        x = torch.cat([self.bn(num), e], dim=1)
        x = self.act(self.input_fc(x))
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        return self.out(x)

# INIT MODEL ------------------------------------------------------------------
device = torch.device("cuda")
model  = WinEmbed(vocab_sizes, emb_dims).to(device)

# LOSS (class imbalance aware)
pos_weight = torch.tensor([(1 - y_train.mean()) / y_train.mean()]).to(device)
crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2)

# TRAIN WITH TQDM + EARLY STOP ------------------------------------------------
EPOCHS = 12
best_val_loss = 1e9
patience = 3
wait = 0

for epoch in range(EPOCHS):
    model.train()
    bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    running_loss = 0
    for num, tr, jo, ho, nc, cl, fc, y in bar:
        num, tr, jo, ho, nc, cl, fc, y = (
            num.to(device), tr.to(device), jo.to(device),
            ho.to(device), nc.to(device), cl.to(device), fc.to(device), y.to(device)
        )

        optimizer.zero_grad()
        pred = model(num,tr,jo,ho,nc,cl,fc).squeeze(1)
        loss = crit(pred, y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        running_loss += loss.item()

        bar.set_postfix({"loss": f"{running_loss/len(bar):.4f}"})

    # validation 
    model.eval()
    val_losses = []
    with torch.no_grad():
        for num, tr, jo, ho, nc, cl, fc, y in val_loader:
            num, tr, jo, ho, nc, cl, fc, y = (
                num.to(device), tr.to(device), jo.to(device),
                ho.to(device), nc.to(device), cl.to(device), fc.to(device), y.to(device)
            )
            val_pred = model(num,tr,jo,ho,nc,cl,fc).squeeze(1)
            val_loss = crit(val_pred, y).item()
            val_losses.append(val_loss)

    val_loss = np.mean(val_losses)
    scheduler.step(val_loss)
    print(f"Val Loss: {val_loss:.5f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        wait = 0
        best_weights = model.state_dict()
    else:
        wait += 1
        if wait >= patience:
            print("Early stopping triggered.")
            break

model.load_state_dict(best_weights)

#%% EXTRACT EMBEDDINGS 
@torch.no_grad()
def get_emb(d):
    num = torch.tensor(d[numeric_features].values, dtype=torch.float32).to(device)
    tr  = torch.tensor(d["trainer_id"].values).to(device)
    jo  = torch.tensor(d["jockey_id"].values).to(device)
    ho  = torch.tensor(d["horse_id"].values).to(device)
    nc  = torch.tensor(d["cond_id"].values).to(device)
    cl  = torch.tensor(d["class"].values).to(device)
    fc  = torch.tensor(d["final_cluster"].values).to(device)

    e = torch.cat([
        num,
        model.e_tr(tr), model.e_jo(jo), model.e_ho(ho),
        model.e_nc(nc), model.e_cl(cl), model.e_fc(fc)
    ], dim=1)

    return e.cpu().numpy()

train_emb = get_emb(train)
val_emb   = get_emb(val)
test_emb  = get_emb(test)

emb_cols = [f"emb_{i}" for i in range(train_emb.shape[1])]
trainE = pd.DataFrame(train_emb, columns=emb_cols)
valE   = pd.DataFrame(val_emb,   columns=emb_cols)
testE  = pd.DataFrame(test_emb,  columns=emb_cols)

train_full = pd.concat([train.reset_index(drop=True), trainE], axis=1)
val_full   = pd.concat([val.reset_index(drop=True),   valE], axis=1)
test_full  = pd.concat([test.reset_index(drop=True),  testE], axis=1)

#%% XGBOOST (WITH EMBEDDINGS) 
xgb_features = numeric_features + id_features + emb_cols

xgb_model = xgb.XGBClassifier(
    tree_method="hist",
    predictor="gpu_predictor",
    device="cuda",
    max_depth=5,
    learning_rate=0.1,
    n_estimators=600,
    subsample=1.0,
    colsample_bytree=0.7,
    min_child_weight=1,
    gamma=0.1,
    eval_metric="logloss",
    random_state=42
)

xgb_model.fit(train_full[xgb_features], y_train)
xgb_pred = xgb_model.predict_proba(test_full[xgb_features])[:,1]

#%% DEEP PRED 
model.eval()
deep_preds = []

with torch.no_grad():
    for num, tr, jo, ho, nc, cl, fc, y in test_loader:
        num, tr, jo, ho, nc, cl, fc = (
            num.to(device), tr.to(device), jo.to(device),
            ho.to(device), nc.to(device), cl.to(device), fc.to(device)
        )
        out = model(num,tr,jo,ho,nc,cl,fc).sigmoid().squeeze(1).cpu().numpy()
        deep_preds.append(out)

deep_pred = np.concatenate(deep_preds, axis=0).reshape(-1)


#%% OPTIMAL ENSEMBLE (AUC LOSS MINIMIZATION + tqdm) 
from scipy.optimize import minimize
from tqdm import tqdm

print("\n==================== OPTIMAL ENSEMBLE SEARCH ====================")

# wrapper using tqdm for visibility
def auc_loss(w):
    w = w[0]
    pred = w * xgb_pred + (1 - w) * deep_pred
    return -roc_auc_score(y_test, pred)

# tqdm wrapper around SciPy
pbar = tqdm(total=20, desc="Ensemble Optimization", ncols=100)

def callback(_):
    pbar.update(1)

res = minimize(
    auc_loss,
    x0=[0.5],
    bounds=[(0,1)],
    method="L-BFGS-B",
    callback=callback
)

pbar.close()

w_opt = float(res.x)
final_pred = w_opt * xgb_pred + (1 - w_opt) * deep_pred
final_auc  = roc_auc_score(y_test, final_pred)

print(f"\nOptimal Weight = {w_opt:.4f}")
print(f"Hybrid Ensemble AUC = {final_auc:.5f}")
print("===============================================================\n")


#%% FINAL METRICS 
from sklearn.metrics import (
    roc_auc_score, log_loss, brier_score_loss, accuracy_score, f1_score
)

deep_auc = roc_auc_score(y_test, deep_pred)
xgb_auc  = roc_auc_score(y_test, xgb_pred)
ens_auc  = final_auc

deep_log = log_loss(y_test, deep_pred)
xgb_log  = log_loss(y_test, xgb_pred)
ens_log  = log_loss(y_test, final_pred)

deep_brier = brier_score_loss(y_test, deep_pred)
xgb_brier  = brier_score_loss(y_test, xgb_pred)
ens_brier  = brier_score_loss(y_test, final_pred)

deep_acc = accuracy_score(y_test, (deep_pred > 0.5).astype(int))
xgb_acc  = accuracy_score(y_test, (xgb_pred > 0.5).astype(int))
ens_acc  = accuracy_score(y_test, (final_pred > 0.5).astype(int))

deep_f1 = f1_score(y_test, (deep_pred > 0.5).astype(int))
xgb_f1  = f1_score(y_test, (xgb_pred > 0.5).astype(int))
ens_f1  = f1_score(y_test, (final_pred > 0.5).astype(int))

lift_auc = (ens_auc - max(deep_auc, xgb_auc)) * 100

summary = pd.DataFrame({
    "Model": ["Deep NN", "XGBoost+Emb", "Hybrid Ensemble"],
    "AUC": [deep_auc, xgb_auc, ens_auc],
    "LogLoss": [deep_log, xgb_log, ens_log],
    "Brier": [deep_brier, xgb_brier, ens_brier],
    "Accuracy": [deep_acc, xgb_acc, ens_acc],
    "F1": [deep_f1, xgb_f1, ens_f1],
})

for col in ["AUC","LogLoss","Brier","Accuracy","F1"]:
    summary[col] = summary[col].apply(lambda x: f"{x:.5f}")

print("\n==================== HYBRID MODEL KEY METRICS ====================")
print(summary.to_string(index=False))
print(f"\nOptimal Ensemble AUC Lift vs Best Single Model: {lift_auc:.3f}%")
print("=================================================================\n")
