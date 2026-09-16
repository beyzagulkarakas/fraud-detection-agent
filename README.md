# Yapay Zeka Ajanı Tabanlı Finansal Dolandırıcılık Tespit Sistemi

IEEE-CIS Fraud Detection veri seti üzerinde geliştirilen, açıklanabilir ve
operasyonel karar üretebilen bir dolandırıcılık tespit sistemi. Biruni
Üniversitesi Bilgisayar Mühendisliği bitirme projesi kapsamında geliştirilmiştir.

## Problem

Kartsız (card-not-present) çevrimiçi ödemelerin artmasıyla dolandırıcılık
girişimleri de artıyor. Zorluk, dengesiz bir sınıflandırma problemi olması
(sahte işlemler tüm işlemlerin yalnızca %3,5'i) ve hata maliyetlerinin simetrik
olmaması: bir dolandırıcılığı kaçırmak doğrudan parasal kayıp yaratırken, meşru
bir işlemi hatalı bloklamak müşteri memnuniyetini zedeliyor. Bu proje, hem
yüksek doğrulukla çalışan hem de verdiği kararı gerekçelendirebilen bir sistem
geliştirmeyi hedefliyor.

## Veri Seti

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)
(Vesta Corporation / IEEE Hesaplamalı İstihbarat Topluluğu, Kaggle) — 590.540
işlem, 434 özellik, %3,5 dolandırıcılık oranı (~28:1 sınıf dengesizliği). Veri
seti boyutu nedeniyle bu repoya dahil edilmemiştir; yukarıdaki linkten
indirilebilir.

## Yöntem

- **Özellik mühendisliği:** 434 ham sütun, eksiklik oranına ve literatür
  bilgisine göre 135 özelliğe indirgendi (kullanıcı kimliği türetme, zaman
  temelli velocity özellikleri, UID/kart bazlı hedef kodlama, V sütunları için
  korelasyon tabanlı seçim).
- **Modeller:** Lojistik regresyon (referans model), XGBoost ve LightGBM;
  her ikisi için hem Grid Search hem Optuna (TPE) ile hiperparametre
  optimizasyonu yapıldı. Ağırlıklı ortalama ensemble stratejileri de
  değerlendirildi.
- **Açıklanabilirlik:** Seçilen modelin kararları SHAP (TreeExplainer) ile
  hem küresel hem işlem bazında yorumlandı.
- **Ablasyon analizi:** Özellik mühendisliği bileşenlerinin katkısı dört
  senaryo ile (ham özellikler, UID'siz, hedef kodlamasız, normalizasyonsuz)
  ayrı ayrı ölçüldü.
- **Karar destek ajanı:** Model skorunu, SHAP açıklamalarını, zaman temelli
  kullanıcı sinyallerini (velocity) ve kural tabanlı risk bayraklarını
  birleştirerek her işlem için ONAYLA / İNCELE / BAYRAKLA kararı üreten
  modüler bir ajan tasarlandı (bkz. `fraud_agent/`).

## Sonuçlar

En iyi model — Optuna ile optimize edilmiş LightGBM — test kümesinde:

| Metrik | LightGBM (Optuna) | Lojistik Regresyon (referans) |
|---|---|---|
| AUC-PR | **0,6307** | 0,2607 |
| AUC-ROC | **0,9179** | 0,8481 |

Referans modele göre AUC-PR'da ~2,4 kat iyileşme sağlandı; belirlenen tüm
başarı kriterleri karşılandı.

**Ablasyon bulguları:** UID tabanlı sahtekarlık geçmişi özellikleri
(`uid_fraud_mean`, `uid_target_enc`) kaldırıldığında AUC-PR ~0,12 puan
düşüyor — bu özellikler modelin en kritik girdileri.

**SHAP bulguları:** Modelin en güçlü sinyalleri ham işlem özelliklerinden
değil, `card1_target_enc` ve `uid_fraud_mean` gibi kart/kullanıcı bazlı
geçmiş davranış özelliklerinden geliyor — bu da modelin gerçek davranışsal
örüntüleri öğrendiğini destekliyor.

Detaylı sayılar ve grafikler `results/` klasöründe, tam metodoloji ve
tartışma `docs/` altındaki tez ve makalede.

## Repo Yapısı

```
fraud_agent/       Karar destek ajanının kaynak kodu (agent, tools, pipeline, config, demo)
notebooks/          Modelleme, ablasyon ve SHAP analiz notebook'ları
results/            Öne çıkan sonuç grafikleri ve karşılaştırma tabloları
docs/               Tez ve makale (PDF)
```

## Kurulum

```bash
git clone https://github.com/beyzagulkarakas/fraud-detection-agent.git
cd fraud-detection-agent
pip install -r requirements.txt
```

Notebook'ları çalıştırmak için IEEE-CIS veri setini yukarıdaki Kaggle
linkinden indirip `train_transaction.csv` ve `train_identity.csv` dosyalarını
kendi veri klasörünüze yerleştirmeniz gerekir (repoya dahil değildir).

## Sınırlılıklar

Çalışma çevrimdışı bir araştırma ortamında değerlendirilmiştir; gerçek
zamanlı üretim ortamındaki gecikme, ölçeklenebilirlik ve kavramsal kayma
(concept drift) davranışı bu kapsamın dışındadır. Detaylar için tez, Bölüm
5.4.

## Ekip

Beyza Gül Karakaş, Zeynep Müderrisoğlu, Serra Gücük — Danışman: Dr. Öğr.
Üyesi Gözde Karataş Baydoğmuş (Biruni Üniversitesi, Bilgisayar Mühendisliği)

## Lisans

MIT
