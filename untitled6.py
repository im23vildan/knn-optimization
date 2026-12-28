import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# 1) Veriyi yükle -------------------------------------------------------------
data = fetch_openml(name="spambase", version=1, as_frame=True)
X = data.data.values
y = data.target.astype(int).values          # 0 = ham (not spam), 1 = spam
print("Örnek sayısı:", X.shape[0], "| Öznitelik sayısı:", X.shape[1])

# Yerel dosyadan okuma (fetch_openml çalışmazsa):
#   spambase.data -> etiketler en son sütunda
# raw = np.loadtxt("spambase.data", delimiter=",")
# X, y = raw[:, :-1], raw[:, -1].astype(int)


# 2) Eğitim / test ayrımı -----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# 3) Ölçekleme ----------------------------------------------------------------
# KNN mesafeye dayalıdır; farklı ölçeklerdeki sütunlar sonucu bozar, bu yüzden
# standardizasyon (ortalama 0, std 1) neredeyse her zaman şarttır.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)           # test seti train istatistikleriyle ölçeklenir


# 4) En iyi k değerini seç (5-katlı çapraz doğrulama) -------------------------
k_values = range(1, 31)
cv_scores = [
    cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train, y_train, cv=5).mean()
    for k in k_values
]
best_k = list(k_values)[int(np.argmax(cv_scores))]
print("En iyi k:", best_k, "| CV doğruluğu: %.4f" % max(cv_scores))


# 5) Modeli eğit ve test setinde değerlendir ----------------------------------
knn = KNeighborsClassifier(n_neighbors=best_k, weights="uniform")  # istersen weights="distance"
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

print("\nTest doğruluğu: %.4f" % accuracy_score(y_test, y_pred))
print("\nKarışıklık matrisi:")
print(confusion_matrix(y_test, y_pred))
print("\nSınıflandırma raporu:")
print(classification_report(y_test, y_pred, target_names=["ham", "spam"], digits=4))
