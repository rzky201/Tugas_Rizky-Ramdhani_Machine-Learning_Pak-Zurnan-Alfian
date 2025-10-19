# Lembar Kerja Pertemuan 4 - Data Preparation (Cleaning Data)
import pandas as pd
df = pd.read_csv("kelulusan_mahasiswa.csv")
print(df.info())
print(df.head())
print(df.isnull().sum())
df = df.drop_duplicates()

import seaborn as sns
import matplotlib.pyplot as plt
sns.boxplot(x=df['IPK'])
plt.title("Boxplot IPK")
plt.show()   
print("\n=== STATISTIK DESKRIPTIF ===")
print(df.describe())
plt.figure(figsize=(6,4))
sns.histplot(df['IPK'], bins=5, kde=True)
plt.title("Distribusi IPK Mahasiswa")
plt.xlabel("IPK")
plt.ylabel("Frekuensi")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus')
plt.title("Hubungan IPK vs Waktu Belajar (Dilihat dari Status Kelulusan)")
plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Korelasi Antar Variabel")
plt.show()

df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']
df.to_csv("processed_kelulusan.csv", index=False)

print("\n=== DATASET BARU DENGAN FITUR TAMBAHAN ===")
print(df.head())
print("\nFile processed_kelulusan.csv berhasil disimpan.")
from sklearn.model_selection import train_test_split
print("Jumlah data sebelum digandakan:", len(df))

df = pd.concat([df] * 3, ignore_index=True)  

print("Jumlah data setelah digandakan:", len(df))
print("Distribusi kelas setelah digandakan:")
print(df['Lulus'].value_counts()) 
X = df.drop('Lulus', axis=1)
y = df['Lulus']
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

# Tampilkan hasil
print("\n=== HASIL SPLIT DATA ===")
print("Train Set      :", X_train.shape)
print("Validation Set :", X_val.shape)
print("Test Set       :", X_test.shape)

# Lembar Kerja Pertemuan 5 - Modeling
X_train.to_csv("X_train.csv", index=False)
X_val.to_csv("X_val.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_val.to_csv("y_val.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("✅ Semua file CSV split telah disimpan di folder proyek!")

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

num_cols = X_train.select_dtypes(include="number").columns
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")), 
        ("sc", StandardScaler())                  
    ]), num_cols),
], remainder="drop")
logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
pipe_lr = Pipeline([("pre", pre), ("clf", logreg)])
pipe_lr.fit(X_train, y_train)
y_val_pred = pipe_lr.predict(X_val)
print("\n=== BASELINE MODEL (Logistic Regression) ===")
print("F1 Score Validation (Macro):", f1_score(y_val, y_val_pred, average="macro"))
print("\n=== Classification Report Validation ===")
print(classification_report(y_val, y_val_pred, digits=3))

from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(
    n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42
)

pipe_rf = Pipeline([("pre", pre), ("clf", rf)])
pipe_rf.fit(X_train, y_train)

y_val_rf = pipe_rf.predict(X_val)
print("\n=== RANDOM FOREST BASELINE ===")
print("RandomForest F1 Score Validation (Macro):", f1_score(y_val, y_val_rf, average="macro"))

from sklearn.model_selection import StratifiedKFold, GridSearchCV
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param = {
    "clf__max_depth": [None, 12, 20, 30],
    "clf__min_samples_split": [2, 5, 10]
}

gs = GridSearchCV(
    pipe_rf,
    param_grid=param,
    cv=skf,
    scoring="f1_macro",
    n_jobs=-1,      # gunakan semua core agar cepat
    verbose=1       # tampilkan progress saat tuning berjalan
)

print("\n=== GridSearchCV DIMULAI... ===")
gs.fit(X_train, y_train)
print("\n=== HASIL GRID SEARCH ===")
print("Best Params:", gs.best_params_)
print("Best Cross-Validation F1 Score:", gs.best_score_)
best_rf = gs.best_estimator_
y_val_best = best_rf.predict(X_val)
print("\nBest RF F1 Score di Validation Set:", f1_score(y_val, y_val_best, average="macro"))
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

y_test_pred = best_rf.predict(X_test)

f1_test = f1_score(y_test, y_test_pred, average="macro")
print("\n=== EVALUASI DI TEST SET ===")
print("F1 Score (Test Set):", f1_test)

cm = confusion_matrix(y_test, y_test_pred)
print("Confusion Matrix:\n", cm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Tidak Lulus", "Lulus"])
disp.plot()

import joblib
final_model = best_rf 

# === SIMPAN MODEL ===
import joblib
joblib.dump(final_model, "model_kelulusan.pkl")
print("✅ Model tersimpan ke model_kelulusan.pkl")

# Lembar Kerja Pertemuan 6 — Random Forest untuk Klasifikasi
import pandas as pd
X_train = pd.read_csv("X_train.csv")
X_val   = pd.read_csv("X_val.csv")
X_test  = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").squeeze("columns")
y_val   = pd.read_csv("y_val.csv").squeeze("columns")
y_test  = pd.read_csv("y_test.csv").squeeze("columns")

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report

num_cols = X_train.select_dtypes(include="number").columns

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
], remainder="drop")

rf = RandomForestClassifier(
    n_estimators=300, max_features="sqrt",
    class_weight="balanced", random_state=42
)

pipe = Pipeline([("pre", pre), ("clf", rf)])
pipe.fit(X_train, y_train)

y_val_pred = pipe.predict(X_val)
print("Baseline RF — F1(val):", f1_score(y_val, y_val_pred, average="macro"))
print(classification_report(y_val, y_val_pred, digits=3))

from sklearn.model_selection import StratifiedKFold, cross_val_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1_macro", n_jobs=-1)
print("CV F1-macro (train):", scores.mean(), "±", scores.std())

from sklearn.model_selection import GridSearchCV

param = {
  "clf__max_depth": [None, 12, 20, 30],
  "clf__min_samples_split": [2, 5, 10]
}

gs = GridSearchCV(pipe, param_grid=param, cv=skf,
                  scoring="f1_macro", n_jobs=-1, verbose=1)
gs.fit(X_train, y_train)
print("Best params:", gs.best_params_)
best_model = gs.best_estimator_
y_val_best = best_model.predict(X_val)
print("Best RF — F1(val):", f1_score(y_val, y_val_best, average="macro"))

from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt

final_model = best_model  # pilih terbaik; jika baseline lebih baik, gunakan pipe

y_test_pred = final_model.predict(X_test)
print("F1(test):", f1_score(y_test, y_test_pred, average="macro"))
print(classification_report(y_test, y_test_pred, digits=3))
print("Confusion Matrix (test):")
print(confusion_matrix(y_test, y_test_pred))

# ROC-AUC (bila ada predict_proba)
if hasattr(final_model, "predict_proba"):
    y_test_proba = final_model.predict_proba(X_test)[:,1]
    try:
        print("ROC-AUC(test):", roc_auc_score(y_test, y_test_proba))
    except:
        pass
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure(); plt.plot(fpr, tpr); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC (test)")
    plt.tight_layout(); plt.savefig("roc_test.png", dpi=120)

    prec, rec, _ = precision_recall_curve(y_test, y_test_proba)
    plt.figure(); plt.plot(rec, prec); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curve (test)")
    plt.tight_layout(); plt.savefig("pr_test.png", dpi=120)
    
    # 6a) Feature importance native (gini)
try:
    import numpy as np
    importances = final_model.named_steps["clf"].feature_importances_
    fn = final_model.named_steps["pre"].get_feature_names_out()
    top = sorted(zip(fn, importances), key=lambda x: x[1], reverse=True)
    print("Top feature importance:")
    for name, val in top[:10]:
        print(f"{name}: {val:.4f}")
except Exception as e:
    print("Feature importance tidak tersedia:", e)

# 6b) (Opsional) Permutation Importance
# from sklearn.inspection import permutation_importance
# r = permutation_importance(final_model, X_val, y_val, n_repeats=10, random_state=42, n_jobs=-1)
# ... (urutkan dan laporkan)

import joblib
joblib.dump(final_model, "rf_model.pkl")
print("Model disimpan sebagai rf_model.pkl")

# Contoh sekali jalan (input fiktif), sesuaikan nama kolom:
import pandas as pd, joblib
mdl = joblib.load("rf_model.pkl")
sample = pd.DataFrame([{
  "IPK": 3.4,
  "Jumlah_Absensi": 4,
  "Waktu_Belajar_Jam": 7,
  "Rasio_Absensi": 4/14,
  "IPK_x_Study": 3.4*7
}])
print("Prediksi:", int(mdl.predict(sample)[0]))

# Lembar Kerja Pertemuan 7 — Artificial Neural Network (ANN) untuk Klasifikasi
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

sc = StandardScaler()
Xs = sc.fit_transform(X)

X_train, X_temp, y_train, y_temp = train_test_split(
    Xs, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

print(X_train.shape, X_val.shape, X_test.shape)

import tensorflow as tf
from tensorflow import keras
from keras import layers

model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")  # klasifikasi biner
])

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",
              metrics=["accuracy","AUC"])
model.summary()

es = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=32,
    callbacks=[es], verbose=1
)

from sklearn.metrics import classification_report, confusion_matrix

loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
print("Test Acc:", acc, "AUC:", auc)

y_proba = model.predict(X_test).ravel()
y_pred = (y_proba >= 0.5).astype(int)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=3))

import matplotlib.pyplot as plt

plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.title("Learning Curve")
plt.tight_layout(); plt.savefig("learning_curve.png", dpi=120)

# Mengubah Jumlah Neuron

# ... (Kode pre-processing tetap sama)

# Eksperimen 1: Model dengan kapasitas lebih besar
model_64 = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation="relu"), # <--- Diubah dari 32 ke 64
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"), # <--- Diubah dari 16 ke 32
    layers.Dense(1, activation="sigmoid")
])

model_64.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",
              metrics=["accuracy","AUC"])

# Latih dan evaluasi model_64
# history_64 = model_64.fit(...)
# ...

# Membandingkan Optimizer
# ... (Kode model tetap sama, misalnya model_64)

# Eksperimen 2: Menggunakan SGD dengan Momentum
sgd_opt = keras.optimizers.SGD(
    learning_rate=0.01, # LR awal yang lebih besar
    momentum=0.9,       # Momentum yang kuat
    nesterov=True       # Nesterov Acceleration
)

model_sgd = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

model_sgd.compile(optimizer=sgd_opt,
              loss="binary_crossentropy",
              metrics=["accuracy","AUC"])

# Latih dan evaluasi model_sgd
# history_sgd = model_sgd.fit(...)
# ...

# Menambahkan Regulasi
# Eksperimen 3: Menambahkan L2 Regularization dan Batch Normalization
from keras import regularizers

model_reg = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    # Batch Normalization di awal (Opsional, bisa juga diletakkan setelah Dense)
    layers.BatchNormalization(),
    
    layers.Dense(
        64, 
        activation="relu",
        # Tambahkan L2 Regularization pada kernel
        kernel_regularizer=regularizers.l2(0.001) 
    ),
    layers.BatchNormalization(), # Batch Norm sebelum activation (atau setelah, tergantung preferensi)
    
    layers.Dropout(0.5), # <--- Dropout lebih besar (dari 0.3 ke 0.5)
    
    layers.Dense(
        32, 
        activation="relu",
        kernel_regularizer=regularizers.l2(0.001)
    ),
    layers.BatchNormalization(),
    
    layers.Dense(1, activation="sigmoid")
])

model_reg.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",
              metrics=["accuracy","AUC"])

# Latih dan evaluasi model_reg
# history_reg = model_reg.fit(...)
# ...

# Pelaporan Metrik F1 dan AUC
# ... (Setelah model.fit)
from sklearn.metrics import classification_report, confusion_matrix

loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
print("Test Accuracy:", acc)
print("Test AUC:", auc) # Sudah dilaporkan

y_proba = model.predict(X_test).ravel()
y_pred = (y_proba >= 0.5).astype(int)

# Classification Report akan mencakup metrik F1-Score
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

print("\n--- Classification Report (Meliputi F1-Score) ---")
print(classification_report(y_test, y_pred, digits=3)) 
# F1-Score untuk kelas 0 dan 1 akan ada di sini.