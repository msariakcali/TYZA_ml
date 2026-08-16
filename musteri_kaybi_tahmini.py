import sys
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

SEED = 7
np.random.seed(SEED)


def veri_uret(n: int = 350) -> pd.DataFrame:
    sehirler = ["İstanbul", "Ankara", "İzmir", "Antalya", "Bursa"]
    planlar = ["Ücretsiz", "Standart", "Premium"]

    yas = np.random.randint(18, 65, size=n)
    uyelik_plani = np.random.choice(planlar, size=n, p=[0.3, 0.45, 0.25])

    plan_carpani = {"Ücretsiz": 400, "Standart": 900, "Premium": 1800}
    ortalama_harcama = np.array(
        [np.random.normal(plan_carpani[p], 250) for p in uyelik_plani]
    )
    ortalama_harcama = np.clip(ortalama_harcama, 50, None).round(2)

    uyelik_suresi_ay = np.random.randint(1, 60, size=n)
    sikayet_sayisi = np.random.poisson(lam=1.2, size=n)
    odeme_gecikme_sayisi = np.random.poisson(lam=0.8, size=n)
    sehir = np.random.choice(sehirler, size=n, p=[0.35, 0.2, 0.2, 0.15, 0.1])

    skor = (
        -0.05 * uyelik_suresi_ay
        + 0.5 * sikayet_sayisi
        + 0.45 * odeme_gecikme_sayisi
        - 0.0009 * ortalama_harcama
        + np.where(uyelik_plani == "Ücretsiz", 1.0, 0.0)
        + np.random.normal(0, 0.6, size=n)
    )
    olasilik = 1 / (1 + np.exp(-skor))
    iptal = (olasilik > np.median(olasilik)).astype(int)

    df = pd.DataFrame(
        {
            "musteri_no": np.arange(1001, 1001 + n),
            "yas": yas,
            "ortalama_harcama": ortalama_harcama,
            "uyelik_suresi_ay": uyelik_suresi_ay,
            "sikayet_sayisi": sikayet_sayisi,
            "odeme_gecikme_sayisi": odeme_gecikme_sayisi,
            "sehir": sehir,
            "uyelik_plani": uyelik_plani,
            "iptal": iptal,
        }
    )

    harcama_bos = np.random.choice(df.index, size=int(0.06 * n), replace=False)
    df.loc[harcama_bos, "ortalama_harcama"] = np.nan

    plan_bos = np.random.choice(df.index, size=int(0.04 * n), replace=False)
    df.loc[plan_bos, "uyelik_plani"] = np.nan

    return df


def bolum(baslik: str) -> None:
    print("\n" + "-" * 70)
    print(baslik)
    print("-" * 70)


def main() -> None:
    df = veri_uret(n=350)
    df.to_csv("eticaret_musteri_verisi.csv", index=False)

    bolum("VERİ İNCELEME")
    print("\nİlk 5 satır:")
    print(df.head())
    print(f"\nBoyut: {df.shape[0]} satır, {df.shape[1]} sütun")
    print("\nHedef değişken (iptal) dağılımı:")
    print(df["iptal"].value_counts())
    print((df["iptal"].value_counts(normalize=True) * 100).round(1).astype(str) + " %")

    bolum("EKSİK DEĞER KONTROLÜ")
    print("\nTemizlik öncesi eksik değer sayıları:")
    print(df.isna().sum())

    df["ortalama_harcama"] = df.groupby("uyelik_plani")["ortalama_harcama"].transform(
        lambda x: x.fillna(x.mean())
    )
    df["ortalama_harcama"] = df["ortalama_harcama"].fillna(df["ortalama_harcama"].median())

    df["uyelik_plani"] = df["uyelik_plani"].fillna(df["uyelik_plani"].mode()[0])

    print("\nTemizlik sonrası eksik değer sayıları:")
    print(df.isna().sum())

    bolum("ÖZNİTELİK MÜHENDİSLİĞİ")

    df["harcama_seviyesi"] = pd.cut(
        df["ortalama_harcama"],
        bins=[0, 600, 1300, np.inf],
        labels=["dusuk", "orta", "yuksek"],
    )

    df["sikayet_var_mi"] = (df["sikayet_sayisi"] > 0).astype(int)

    df["odeme_gecikme_var_mi"] = (df["odeme_gecikme_sayisi"] > 0).astype(int)

    df["uyelik_yili"] = (df["uyelik_suresi_ay"] / 12).round(2)

    print("\nEklenen öznitelikler: harcama_seviyesi, sikayet_var_mi, "
          "odeme_gecikme_var_mi, uyelik_yili")
    print(df[["ortalama_harcama", "harcama_seviyesi", "sikayet_sayisi",
              "sikayet_var_mi", "odeme_gecikme_sayisi", "odeme_gecikme_var_mi",
              "uyelik_yili"]].head())

    bolum("KATEGORİK KODLAMA (Label Encoding + One-Hot Encoding)")

    plan_sirasi = {"Ücretsiz": 0, "Standart": 1, "Premium": 2}
    df["uyelik_plani_kod"] = df["uyelik_plani"].map(plan_sirasi)

    df_encoded = pd.get_dummies(df, columns=["sehir", "harcama_seviyesi"], drop_first=True)
    df_encoded = df_encoded.drop(columns=["musteri_no", "uyelik_plani"])

    print("\nKodlama sonrası sütunlar:")
    print(df_encoded.columns.tolist())

    bolum("TRAIN / VALIDATION / TEST BÖLME")

    X = df_encoded.drop(columns=["iptal"])
    y = df_encoded["iptal"]

    X_gecici, X_test, y_gecici, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=SEED
    )
    val_orani = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_gecici, y_gecici, test_size=val_orani, stratify=y_gecici, random_state=SEED
    )

    print(f"\nTrain:      {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Test:       {X_test.shape}")

    bolum("ÖLÇEKLEME (MinMaxScaler)")

    sayisal_kolonlar = ["yas", "ortalama_harcama", "uyelik_suresi_ay",
                         "sikayet_sayisi", "odeme_gecikme_sayisi", "uyelik_yili"]

    scaler = MinMaxScaler()
    X_train_s = X_train.copy()
    X_val_s = X_val.copy()
    X_test_s = X_test.copy()

    X_train_s[sayisal_kolonlar] = scaler.fit_transform(X_train[sayisal_kolonlar])
    X_val_s[sayisal_kolonlar] = scaler.transform(X_val[sayisal_kolonlar])
    X_test_s[sayisal_kolonlar] = scaler.transform(X_test[sayisal_kolonlar])

    print("\nÖlçekleme tamamlandı (scaler yalnızca train ile fit edildi).")

    bolum("MODEL EĞİTİMİ")

    modeller = {
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNN (k=7, bonus)": KNeighborsClassifier(n_neighbors=7),
    }

    for ad, model in modeller.items():
        model.fit(X_train_s, y_train)
        print(f"  - {ad} eğitildi.")

    bolum("VALIDATION SONUÇLARI")

    val_metrikleri = {}
    for ad, model in modeller.items():
        tahmin = model.predict(X_val_s)
        metrikler = {
            "accuracy": accuracy_score(y_val, tahmin),
            "precision": precision_score(y_val, tahmin),
            "recall": recall_score(y_val, tahmin),
            "f1": f1_score(y_val, tahmin),
        }
        val_metrikleri[ad] = metrikler
        print(f"\n{ad}:")
        for k, v in metrikler.items():
            print(f"  {k:<10}: {v:.3f}")

    secilen_ad = max(val_metrikleri, key=lambda a: val_metrikleri[a]["f1"])
    secilen_model = modeller[secilen_ad]
    print(f"\n>>> Validation F1-score'a göre seçilen model: {secilen_ad}")

    bolum("TEST SONUÇLARI")

    test_tahmin = secilen_model.predict(X_test_s)
    acc = accuracy_score(y_test, test_tahmin)
    prec = precision_score(y_test, test_tahmin)
    rec = recall_score(y_test, test_tahmin)
    f1 = f1_score(y_test, test_tahmin)
    cm = confusion_matrix(y_test, test_tahmin)

    print(f"\nModel: {secilen_ad}")
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall   : {rec:.3f}")
    print(f"F1-score : {f1:.3f}")

    print("\nConfusion Matrix:")
    print("                    Tahmin: Devam (0)   Tahmin: İptal (1)")
    print(f"Gerçek: Devam (0)       {cm[0][0]:<15}     {cm[0][1]}")
    print(f"Gerçek: İptal (1)       {cm[1][0]:<15}     {cm[1][1]}")

    print("\nDetaylı rapor:")
    print(classification_report(y_test, test_tahmin, target_names=["Devam (0)", "İptal (1)"]))

    bolum("SONUÇ YORUMU")

    val_f1 = val_metrikleri[secilen_ad]["f1"]
    fark = val_f1 - f1

    if fark > 0.12:
        tutarlilik = (
            f"Test F1-score'u ({f1:.3f}), validation F1-score'undan ({val_f1:.3f}) "
            "belirgin şekilde düşük çıktı; bu, seçilen modelin train/validation verisine "
            "bir miktar fazla uyum sağladığını (overfitting) gösterebilir."
        )
    else:
        tutarlilik = (
            f"Test F1-score'u ({f1:.3f}) validation F1-score'una ({val_f1:.3f}) yakın "
            "çıktı; bu da modelin genelleme performansının tutarlı olduğunu gösteriyor."
        )

    yorum = (
        f"Validation seti üzerinde en yüksek F1-score'u '{secilen_ad}' modeli "
        f"({val_f1:.3f}) elde etti ve test verisinde bu model kullanıldı. {tutarlilik}\n\n"
        "Bu veri setinde iptal kararını en çok etkileyen değişkenler üyelik süresi, "
        "şikayet sayısı, ödeme gecikme sayısı ve üyelik planıdır. Decision Tree bu tip "
        "eşik-tabanlı ilişkileri (örneğin 'şikayet sayısı > 2 ise iptal olasılığı çok "
        "artar' gibi) yakalamada güçlüdür ve genellikle Logistic Regression'a kıyasla "
        "biraz daha esnek sınırlar çizebilir. Logistic Regression ise değişkenler "
        "arasındaki ilişki büyük ölçüde doğrusala yakınsa güçlü ve yorumlanabilir bir "
        "taban çizgisi sunar. KNN, MinMaxScaler ile ölçeklenmiş veride makul çalışsa da "
        "komşuluk sayısı (k) seçimine ve one-hot sütunların sayısına duyarlıdır."
    )
    print(yorum)


class CiktiYoneticisi:
    def __init__(self, dosya_yolu: str):
        self.terminal = sys.stdout
        self.dosya = open(dosya_yolu, "w", encoding="utf-8")

    def write(self, mesaj):
        self.terminal.write(mesaj)
        self.dosya.write(mesaj)

    def flush(self):
        self.terminal.flush()
        self.dosya.flush()

    def close(self):
        self.dosya.close()


if __name__ == "__main__":
    cikti_yoneticisi = CiktiYoneticisi("cikti.txt")
    sys.stdout = cikti_yoneticisi
    try:
        main()
    finally:
        sys.stdout = cikti_yoneticisi.terminal
        cikti_yoneticisi.close()
