# E-Ticaret Müşteri Kaybı (İptal) Tahmini — Temel Makine Öğrenmesi Akışı

Türkiye Yapay Zeka Akademisi — Makine Öğrenmesi Ara Ödevi

## Projenin Amacı

Bu proje, bir **e-ticaret / online alışveriş platformunda müşterinin
üyeliğini iptal edip etmeyeceğini** tahmin eden temel bir makine
öğrenmesi akışını uygular: veri oluşturma, veri inceleme, eksik değer
temizliği, öznitelik mühendisliği, kategorik kodlama, ölçekleme,
train/validation/test bölme, model eğitimi ve değerlendirme.

## Veri Seti

Hazır bir veri seti kullanılmadığı için `musteri_kaybi_tahmini.py`
içindeki `veri_uret()` fonksiyonu ile 350 satırlık sentetik bir
e-ticaret müşteri veri seti üretilmiştir. Script çalıştırıldığında bu
veri `eticaret_musteri_verisi.csv` olarak da kaydedilir.

Sütunlar:

| Sütun | Açıklama |
|---|---|
| `musteri_no` | Benzersiz müşteri kimliği |
| `yas` | Müşteri yaşı |
| `ortalama_harcama` | Aylık ortalama harcama (TL) |
| `uyelik_suresi_ay` | Kaç aydır üye olduğu |
| `sikayet_sayisi` | Açılan şikayet/talep sayısı |
| `odeme_gecikme_sayisi` | Geç ödeme yapılan sipariş sayısı |
| `sehir` | Kategorik: İstanbul, Ankara, İzmir, Antalya, Bursa |
| `uyelik_plani` | Kategorik (sıralı): Ücretsiz, Standart, Premium |
| `iptal` | Hedef değişken: 0 = devam eder, 1 = iptal eder |

`ortalama_harcama` ve `uyelik_plani` sütunlarına kasıtlı olarak eksik
değerler eklenmiştir.

## Uygulanan Akış

1. Sentetik veri üretimi
2. Veri inceleme (ilk satırlar, boyut, hedef değişken dağılımı)
3. Eksik değer temizliği:
   - `ortalama_harcama`: aynı üyelik planındaki müşterilerin **grup
     ortalaması** ile dolduruldu (kalan varsa genel medyan ile)
   - `uyelik_plani`: en sık görülen değer (mod) ile dolduruldu
4. Öznitelik mühendisliği:
   - `harcama_seviyesi` (düşük / orta / yüksek)
   - `sikayet_var_mi` (0/1)
   - `odeme_gecikme_var_mi` (0/1)
   - `uyelik_yili` (ay → yıl)
5. Kategorik kodlama:
   - `uyelik_plani` **sıralı** bir değişken olduğu için (Ücretsiz <
     Standart < Premium) **Label Encoding** kullanıldı
   - `sehir` ve `harcama_seviyesi` sıralı olmadığı için **One-Hot
     Encoding** kullanıldı
6. Train (%70) / Validation (%15) / Test (%15) bölme — `stratify=y` ile
7. Sayısal değişkenlerde **MinMaxScaler** ile 0–1 aralığına ölçekleme
   (yalnızca train verisiyle fit edilip val/test'e transform uygulandı)
8. Model eğitimi: **Decision Tree**, **Logistic Regression**, bonus
   olarak **KNN (k=7)**
9. Validation seti üzerinde F1-score'a göre model karşılaştırma
10. Seçilen modelin test seti üzerinde değerlendirilmesi: accuracy,
    precision, recall, F1-score, confusion matrix
11. Otomatik, sonuçlara göre dinamik üretilen kısa yorum

## Nasıl Çalıştırılır

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt

python musteri_kaybi_tahmini.py
```

Script konsola tüm adımların çıktısını sırayla yazdırır ve kullanılan
veri setini `eticaret_musteri_verisi.csv` olarak kaydeder.

## Kısa Sonuç Yorumu

Validation seti üzerinde F1-score'a göre karşılaştırıldığında, bu veri
setinde **Logistic Regression** modeli Decision Tree ve KNN'e kıyasla
en yüksek F1-score'u elde etmiştir (≈0.77). Test setinde F1-score
≈0.87 çıkmıştır; bu, validation sonucuna yakın (hatta biraz daha
yüksek) olduğu için modelin **overfit olmadığını**, genelleme
performansının tutarlı olduğunu göstermektedir.

İptal kararını en çok etkileyen değişkenler üyelik süresi, şikayet
sayısı, ödeme gecikme sayısı ve üyelik planıdır. Bu değişkenler
arasındaki ilişki büyük ölçüde doğrusala yakın olduğu için Logistic
Regression güçlü ve yorumlanabilir bir sonuç vermiştir. Decision Tree,
eşik-tabanlı ilişkileri yakalamada güçlü olsa da bu veri setinde küçük
bir performans farkıyla ikinci sırada kalmıştır; KNN ise komşuluk
sayısı (k) ve one-hot sütunların boyutuna duyarlı olduğu için benzer,
biraz daha düşük bir performans göstermiştir.

*(Script çalıştırıldığında sondaki yorum, o çalıştırmanın gerçek
sonuçlarına göre dinamik olarak üretilir; sayısal değerler `SEED`
sabit olsa da ortam/versiyon farklarına göre ufak değişiklikler
gösterebilir.)*

## Dosya Yapısı

```
.
├── musteri_kaybi_tahmini.py       # Ana script (tüm akış burada)
├── eticaret_musteri_verisi.csv    # Script çalıştırıldığında üretilen veri seti
├── requirements.txt               # Gerekli Python paketleri
└── README.md                      # Bu dosya
```
