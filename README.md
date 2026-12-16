# Yapay Zeka Ajanı Tabanlı Finansal Dolandırıcılık Tespit Sistemi

Çevrimiçi ödeme işlemlerini inceleyip her biri için **ONAYLA / İNCELE / BAYRAKLA** kararı veren ve kararını gerekçesiyle açıklayan bir karar destek sistemi. LightGBM skorunu, SHAP açıklamalarını, kullanıcı davranış sinyallerini ve kural tabanlı risk bayraklarını bir araya getirir.

- **Veri:** IEEE-CIS Fraud Detection, 590.540 işlem
- **Sonuç:** AUC-PR 0,6307 (referans model: 0,2607), AUC-ROC 0,9179
- **Yayın:** IEEE ATEEC 2026 konferansında sunuldu
- **Kapsam:** Biruni Üniversitesi Bilgisayar Mühendisliği bitirme projesi

## Problem

Kartsız (card-not-present) ödemeler arttıkça dolandırıcılık girişimleri de artıyor. Problemi zorlaştıran iki şey var:

- **Dengesiz veri:** Sahte işlemler tüm işlemlerin yalnızca %3,5'i.
- **Farklı hata maliyetleri:** Kaçırılan bir dolandırıcılık doğrudan para kaybettirir, yanlış engellenen bir işlem ise müşteriyi mağdur eder.

Bu yüzden proje yalnızca bir risk skoru üretmekle kalmaz, kararın nedenini de gösterir.

## Sistem Akışı

```mermaid
flowchart TD
    A[İşlem verisi] --> B[Özellik mühendisliği]
    B --> C[LightGBM risk skoru]
    C --> D[SHAP açıklaması]
    B --> E[Velocity sinyalleri]
    B --> F[Kural tabanlı risk bayrakları]
    C --> G[Karar destek ajanı]
    D --> G
    E --> G
    F --> G
    G --> H[ONAYLA / İNCELE / BAYRAKLA ve gerekçe]
```

## Veri Seti

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Vesta Corporation ve IEEE Computational Intelligence Society, Kaggle): 590.540 işlem, 434 özellik, yaklaşık 28:1 sınıf dengesizliği.

Veri seti bu repoda yer almaz, yukarıdaki bağlantıdan indirilebilir.

## Yöntem

- **Özellik mühendisliği:** 434 ham sütun, eksiklik oranı ve literatür bilgisine göre 135 özelliğe indirildi. Kullanıcı kimliği (UID) türetildi; zaman temelli velocity özellikleri ile UID ve kart bazlı hedef kodlama eklendi. V sütunları korelasyona göre seçildi.
- **Modeller:** Lojistik regresyon (referans), XGBoost ve LightGBM karşılaştırıldı. XGBoost ve LightGBM için Grid Search ve Optuna (TPE) ile hiperparametre araması yapıldı. Ağırlıklı ortalama ensemble yaklaşımları da denendi.
- **Açıklanabilirlik:** Seçilen model SHAP (TreeExplainer) ile hem genel hem işlem bazında yorumlandı.
- **Ablasyon analizi:** Özellik gruplarının katkısı dört senaryoda ölçüldü: ham özellikler, UID'siz, hedef kodlamasız ve normalizasyonsuz.
- **Karar destek ajanı:** Skoru, açıklamaları, velocity sinyallerini ve risk bayraklarını birleştirip karar üreten modüler bir yapı (`fraud_agent/`).

## Sonuçlar

En iyi sonucu Optuna ile optimize edilen LightGBM verdi (test kümesi):

| Metrik | LightGBM (Optuna) | Lojistik regresyon (referans) |
|---|---|---|
| AUC-PR | **0,6307** | 0,2607 |
| AUC-ROC | **0,9179** | 0,8481 |

- AUC-PR, referans modele göre yaklaşık 2,4 kat arttı. Sınıflar dengesiz olduğu için bu metrik AUC-ROC'tan daha belirleyici.
- UID tabanlı geçmiş özellikleri (`uid_fraud_mean`, `uid_target_enc`) çıkarıldığında AUC-PR yaklaşık 0,12 puan düşüyor.
- SHAP analizinde `card1_target_enc` ve `uid_fraud_mean` öne çıkıyor. Yani kart ve kullanıcı geçmişi, ham işlem bilgilerinden daha ayırt edici.

Grafikler ve karşılaştırma tabloları `results/`, ayrıntılı metodoloji `docs/` klasöründe.

## Repo Yapısı

```text
fraud_agent/    Karar destek ajanı (agent, tools, pipeline, config, demo)
notebooks/      Modelleme, ablasyon ve SHAP analizleri
results/        Grafikler ve karşılaştırma tabloları
docs/           Tez ve makale (PDF)
```

## Kurulum

```bash
git clone https://github.com/beyzagulkarakas/fraud-detection-agent.git
cd fraud-detection-agent
pip install -r requirements.txt
```

Notebook'ları çalıştırmak için `train_transaction.csv` ve `train_identity.csv` dosyalarını Kaggle'dan indirip kendi veri klasörünüze yerleştirin.

## Sınırlılıklar

- Sistem çevrimdışı bir araştırma ortamında değerlendirildi. Gerçek zamanlı kullanımdaki gecikme, ölçeklenebilirlik ve kavramsal kayma (concept drift) incelenmedi.
- Karar eşikleri test kümesi üzerinde seçildi. Bu nedenle eşiğe bağlı metrikler iyimser olabilir; AUC-PR ve AUC-ROC eşikten bağımsızdır.

Ayrıntılar için tezin 5.4 numaralı bölümüne bakılabilir.

## Yayın

B. G. Karakaş, Z. Müderrisoğlu, G. Karataş Baydoğmuş, Ö. K. Şahingöz, "AI Agent-Based Financial Fraud Detection System", IEEE ATEEC 2026, Diyarbakır, Kasım 2026.


## Lisans

MIT
