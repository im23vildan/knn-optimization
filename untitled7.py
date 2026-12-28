import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_curve, auc, ConfusionMatrixDisplay)


# 1) Veriyi yükle -------------------------------------------------------------
data = fetch_openml(name="spambase", version=1, as_frame=True)
X = data.data.values
y = data.target.astype(int).values          # 0 = ham, 1 = spam
print("Örnek sayısı:", X.shape[0], "| Öznitelik sayısı:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2) Ölçekleme ----------------------------------------------------------------
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)         # test seti train istatistikleriyle ölçeklenir

# 3) En iyi k (tüm özniteliklerle, weights="distance", 5-katlı CV) ------------
k_values = range(1, 31)
cv_k = [
    cross_val_score(KNeighborsClassifier(n_neighbors=k, weights="distance"),
                    X_train_s, y_train, cv=5).mean()
    for k in k_values
]
best_k = list(k_values)[int(np.argmax(cv_k))]
print("En iyi k:", best_k, "| CV doğruluğu: %.4f" % max(cv_k))

# 4) UYGULANAN YÖNTEM: mutual information ile öznitelik seçimi ----------------
# MI skorları SADECE eğitim setinde hesaplanır (sızıntı önlemek için);
# sütunlar bilgi taşıma miktarına göre sıralanır.
mi = mutual_info_classif(X_train_s, y_train, random_state=42)
order = np.argsort(mi)[::-1]                # en bilgilendirici sütundan başlayarak

feat_counts = [5, 10, 15, 20, 25, 30, 40, 57]
cv_feat = []
for k_feat in feat_counts:
    sel = order[:k_feat]
    score = cross_val_score(KNeighborsClassifier(n_neighbors=best_k, weights="distance"),
                            X_train_s[:, sel], y_train, cv=5).mean()
    cv_feat.append(score)
    print("  %2d öznitelik -> CV doğruluk: %.4f" % (k_feat, score))

best_feat = feat_counts[int(np.argmax(cv_feat))]
sel = order[:best_feat]
print("Seçilen öznitelik sayısı:", best_feat)

# 5) Modeli eğit ve test setinde değerlendir ----------------------------------
knn = KNeighborsClassifier(n_neighbors=best_k, weights="distance")
knn.fit(X_train_s[:, sel], y_train)
y_pred = knn.predict(X_test_s[:, sel])
y_prob = knn.predict_proba(X_test_s[:, sel])[:, 1]   # ROC için spam olasılıkları

print("\nTest doğruluğu: %.4f" % accuracy_score(y_test, y_pred))
print("\nKarışıklık matrisi:")
print(confusion_matrix(y_test, y_pred))
print("\nSınıflandırma raporu:")
print(classification_report(y_test, y_pred, target_names=["ham", "spam"], digits=4))

# 6) ROC eğrisi ---------------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, lw=2, label="KNN (AUC = %.4f)" % roc_auc)
plt.plot([0, 1], [0, 1], "k--", label="şans düzeyi")
plt.xlabel("Yanlış pozitif oranı")
plt.ylabel("Doğru pozitif oranı")
plt.title("ROC eğrisi - spam KNN")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_egrisi.png", dpi=150)

# 7) Karışıklık matrisi -------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Karışıklık matrisi - spam KNN")
plt.tight_layout()
plt.savefig("karisiklik_matrisi.png", dpi=150)

plt.show()