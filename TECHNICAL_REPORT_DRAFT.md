# CSE 655 Teknik Proje Raporu Taslağı

> **Taslak notu:** Bu belge, mevcut kod ve kaydedilmiş sonuçlardan oluşturulmuş
> bir çalışma taslağıdır; teslim edilecek son rapor değildir. Köşeli parantezli
> alanları tamamlayın, kaynakları doğrulayın ve bölüm yönergesindeki sayfa/
> biçim kurallarına göre düzenleyin. Sayısal sonuçları değiştirmeyin veya
> raporlanmamış deneyleri yapılmış gibi göstermeyin.

## Başlık sayfası

**Green CNNs for Image Regression: Yearbook Portraitlarından Yıl Tahmini**  
CSE 655 — [Dönem/yıl]  
Öğrenci: [Ad Soyad]  
Öğrenci numarası: [Numara]  
Tarih: [Teslim tarihi]

## Bu taslağı tamamlayacak yapay zekâya/editöre not

- Bu taslaktaki değerleri kaynak çıktılarla çapraz kontrol et; veri yoksa
  uydurma. Emin olunmayan anlatımı `[DOĞRULA]` olarak işaretle.
- Raporu, dersin teknik rapor sayfa sınırına (README'de belirtilen en çok
  10 sayfa + ekler) uyacak biçimde düzenle.
- Raporu İngilizce isteniyorsa Türkçe metni çevir; model adlarını, metrikleri,
  birimleri ve eşikleri aynen koru.
- Dataset atfının yazar/yıl bilgilerini ve MIT lisansı ifadesini kaynak
  sayfalarından doğrula. Kod deposu lisansı ile veri kümesi lisansını birbirine
  karıştırma.
- Sabit testteki sonucu ana sonuç, küçük bağımsız holdout'u ise sınırlı ek
  sağlamlık kontrolü olarak sun. İkisini tek bir sonuçmuş gibi birleştirme.
- CPU CodeCarbon değerlerini doğrudan wattmetre ölçümü gibi sunma. Türkiye
  şebeke faktörü varsayımını, CodeCarbon tahminini ve eski konum kayıtlarının
  nasıl normalize edildiğini açıkla.
- ImageNet ön eğitim enerjisinin ölçülen proje enerjisine dahil olmadığını
  belirt; bilinmeyen tarihsel karbon değerleri tahmin etme.
- Grup MAE sonuçlarını yorumla fakat grup örnek sayıları mevcut rapor
  özetlerinde yoksa sayı uydurma. Gerekiyorsa test metadata'sından sayıları
  ayrıca doğrula.
- Raporun sonuna AI kullanım raporunun yerine geçmeyen kısa bir şeffaflık
  notu koy; ayrı AI Usage Report'u ayrıca teslim et.

## Özet

Bu projede yearbook portrelerinden fotoğrafın çekildiği/yılbook'ta yer aldığı
takvim yılını tahmin eden bir görüntü regresyon sistemi geliştirilmiştir.
Çalışmanın amacı, sıfırdan eğitilmiş küçük bir CNN'in doğruluğunu standart
ImageNet ön eğitimli modellerle karşılaştırırken hesaplama ve karbon
maliyetlerini de değerlendirmektir. Veri kümesinden 9.000 portrelik, beş yıllık
dönemlere göre örneklenmiş bir alt küme hazırlanmış; aynı yearbook grubunun
eğitim, doğrulama ve test bölmelerine dağılmaması sağlanmıştır. Seçilmiş CNN,
6.310 eğitim görüntüsüyle ve doğrulama MAE'sine göre seçilmiş ayarlarla
eğitilmiştir.

Sabit 1.341 görüntülük testte seçilmiş CNN'in MAE'si 12,78 yıl (RMSE 16,99,
R² 0,609) olmuştur. Sonuç, baseline tabanlı 13,99 yıl sınırını ve standart
model karşılaştırmasındaki 28,31 yıl sınırını geçmiştir. CNN 116.233 parametre,
193,99 MFLOPs/görüntü ve yaklaşık 0,49 MB checkpoint boyutuna sahiptir.
CodeCarbon ile kaydedilen CPU enerji değerleri tahmini olup, açık Türkiye
şebeke yoğunluğuyla normalize edilmiştir. Daha küçük bağımsız holdout'ta CNN
baseline oranı koşulunu geçememiştir; bu durum genelleme konusunda ihtiyat
gerektirir.

**Anahtar kelimeler:** görüntü regresyonu, CNN, yearbook, model verimliliği,
karbon ayak izi, grup bazlı bölme

## 1. Problem tanımı ve hedefler

### 1.1 Problem

Girdi, yearbook portresinin gri tonlamalı görüntüsü; hedef ise dosya adından
çıkarılan 1905–2013 aralığındaki yıldır. Problem sınıflandırma değil, tek
sayısal çıktı üreten regresyon olarak kurulmuştur. Ağ hedefi sabit uç noktalarla
`(year - 1905) / 108` biçiminde ölçeklenmiş; raporlama ve değerlendirme
metrikleri tekrar takvim yılı birimine çevrilmiştir.

### 1.2 Araştırma soruları

1. Küçük ve sıfırdan eğitilmiş bir CNN, paylaşılan sabit testte baseline ve
   standart mimarilere göre yeterli yıl tahmin doğruluğu sağlayabilir mi?
2. Kendi CNN'inin 64×64 yerine 96×96 girdi kullanması doğruluk ve kaynak
   tüketimini nasıl değiştirir?
3. Doğruluk, model boyutu, işlem maliyeti, gecikme ve ölçülen/tahmin edilen
   enerji arasında nasıl bir denge vardır?

### 1.3 Başarı ölçütü

Proje kabul kuralı iki koşulun birlikte sağlanmasını gerektirir:

`MAE_own <= 1.15 × MAE_best_standard`

ve

`MAE_own <= 0.60 × MAE_mean_baseline`.

Sabit testte sınırlar sırasıyla `1.15 × 24.614 = 28.306` yıl ve
`0.60 × 23.312 = 13.987` yıldır. Seçilmiş CNN'in MAE'si 12.781 yıl olup
iki koşulu da sağlamıştır.

## 2. Veri kümesi ve deney tasarımı

### 2.1 Kaynak, lisans ve etik

Yerel veri klasörü `faces_aligned_small_mirrored_co_aligned_cropped_cleaned`
olarak adlandırılmıştır. Dosya adı yapısı `year_state_city_school_id`;
cinsiyet etiketi üst klasörden (`F`/`M`), yıl dosya adının ilk alanından,
yearbook grubu ise ilk dört alandan çıkarılır.

Provenance için proje README'sinde `p-lambda/gradual_domain_adaptation`
deposundaki dataset referansı ve ona bağlı arşiv gösterilmiştir. Veri kümesi
lisansı, kod deposu lisansından ayrı değerlendirilmiştir: Wild-Time-Data'nın
dataset lisans listesi Yearbook'u MIT License olarak listeler. Bu, görsellerin
mahremiyet/etik değerlendirmesini ortadan kaldırmaz. Teslimden önce dataset
yazarları, doğru bibliyografik atıf, veri edinme tarihi ve MIT lisans sayfası
yeniden doğrulanmalıdır.

Kaynaklar:

- Dataset/provenance deposu:
  <https://github.com/p-lambda/gradual_domain_adaptation>
- README'de bağlantısı verilen arşiv:
  <https://www.dropbox.com/s/ubjjoo0b2wz4vgz/faces_aligned_small_mirrored_co_aligned_cropped_cleaned.tar.gz?dl=0>
- Yearbook için dataset-level lisans listesi:
  <https://github.com/wistuba/Wild-Time-Data#licenses>

### 2.2 Temizleme ve alt küme seçimi

Kod, aynı cinsiyet ve yearbook içinde tam kopya ve yatay çevrilmiş kopyaları
görüntü pikselleriyle kontrol ederek kaldırır. Ardından 9.000'e kadar görüntü,
beş yıllık zaman dilimlerine su-doldurma (water-filling) yaklaşımıyla dağıtılır;
her dilimde mümkün olduğunca F/M dengesi gözetilir. Bu tercih, yıl dağılımını
tek bir yoğun dönemde toplamamak ve veri miktarını/CPU maliyetini sınırlamak
için yapılmıştır. Mevcut deney alt kümesi 9.000 portredir.

Görüntüler 64×64 gri tonlamaya (ana model ve standart karşılaştırıcılar) ve
ablation için 96×96 boyuta yeniden örneklenmiştir. Kendi CNN'ine tek kanallı
görüntü verilir; ImageNet mimarilerinde gri kanal üç kanala kopyalanıp ImageNet
ortalama/standart sapmasıyla normalize edilir.

### 2.3 Bölme ve sızıntı kontrolü

Sabit rastgelelik tohumu 42'dir. Bölme, yılbook grupları bölünmeyecek şekilde
yaklaşık %70/%15/%15 oranında train/validation/test yapılmıştır. Ana deneyde
adetler şöyledir:

| Bölme | Görüntü |
|---|---:|
| Eğitim | 6.310 |
| Doğrulama | 1.349 |
| Sabit test | 1.341 |
| Toplam | 9.000 |

Yılbook gruplarının bölmeler arasında kesişmediği kontrol edilmiştir (ana
bölmede toplam 754 grup). Model/hiperparametre seçimi validation MAE ile
yapılmıştır; sabit test seçme/tuning amacıyla kullanılmamıştır. Seçilmiş
checkpoint'in test raporu ve acceptance JSON'u split fingerprint'iyle
eşleştirilmiştir.

Ek olarak ana split'te görülmeyen 60 yearbook grubundan 276 görüntülük küçük,
bağımsız bir holdout oluşturulmuş ve final modeller burada bir kez
değerlendirilmiştir. Bu sonuç ana testle birleştirilmemelidir.

### 2.4 Baseline

Baseline, yalnızca eğitim etiketlerinden hesaplanan ortalama yılı tüm
değerlendirme örneklerine tahmin eder. Sabit test baseline MAE'si 23,312
yıldır. Test etiketlerinden baseline parametresi hesaplanmamıştır.

## 3. Yöntem

### 3.1 Kendi CNN mimarisi

Kendi CNN'i sıfırdan başlatılan, 116.233 parametreli, tek çıkışlı regresyon
ağıdır. Gri tonlamalı 64×64 girdiye 24 kanallı 3×3 convolution stem uygulanır.
Ardından 24, 48 ve 64 kanal genişliğinde üç residual stage bulunur; ikinci ve
üçüncü stage stride 2 ile uzamsal boyutu düşürür. Son aşamada 64 kanalda
depthwise-separable residual blok, global average pooling, dropout (p=0,2) ve
tek nöronlu doğrusal regresyon başlığı vardır.

Residual bağlantılar, kanal/çözünürlük değişmediğinde identity; değiştiğinde
stride ve 1×1 convolution ile uyumlanır. Depthwise-separable blok, uzamsal ve
kanallar arası dönüşümü ayırarak hesaplama maliyetini düşürmeyi hedefler.
Global pooling tam bağlantılı büyük katman ihtiyacını azaltır. Bu gerekçeler
mimari tasarım motivasyonudur; ölçülen doğruluk/enerji bulguları Bölüm 5'te
ayrı raporlanır.

64×64 ana girdi için THOP ile ölçülen değer 96.993.408 MAC/görüntü ve
193,987 MFLOPs/görüntüdür (raporda kullanılan convention: iki FLOP/MAC).
Layer-table CSV'leri her katmanın çıktı şekli, parametre sayısı, receptive
field ve MAC bilgisini verir. 96×96 için toplam 436,470 MFLOPs/görüntüdür.

**Şekil 1.** Kendi CNN mimarisi ve katman tablosu.  
Eklenecek: `yearbook_work/reports/own_cnn_v2_64_layer_table.csv` içinden
okunaklı bir mimari çizimi veya özet tablo.

### 3.2 Eğitim ve düzenlileştirme

Seçilmiş checkpoint `lr=0.0007`, en çok 10 epoch ile validation-only küçük
arama sonucunda belirlenmiştir. Her epoch'ta 6.310 eğitim örneği kullanılır;
batch size 32 olduğundan son eksik batch dahil yaklaşık 198 optimizer adımı/
epoch, toplam yaklaşık 1.980 adım vardır. Eğitim augmentasyonları yalnızca
train split'te uygulanır: yatay çevirme, en fazla 2 piksel kaydırma ve hafif
parlaklık/kontrast değişikliği. Görüntü değerleri kendi CNN için [-1,1]
aralığına ölçeklenir.

Optimizasyon AdamW (weight decay `1e-4`), OneCycle learning-rate schedule ve
Huber kaybıdır. Huber delta 5 yıl olarak seçilmiştir; küçük hatalarda
kareli kayıp, büyük hatalarda daha dayanıklı doğrusal büyüme sağlar. Early
stopping ve en iyi checkpoint seçimi yalnızca validation MAE üzerinden
yapılır. Sabit test kümesi eğitim fonksiyonuna verilmez.

Validation aramasındaki ölçülmüş adaylar:

| Deneme | Epoch üst sınırı | LR | Validation MAE (yıl) |
|---|---:|---:|---:|
| Mevcut 64px CNN | 6 | 0,0010 | 13,682 |
| Seçilmiş CNN | 10 | 0,0007 | 12,690 |
| Alternatif CNN | 10 | 0,0005 | 13,024 |

Seçim validation MAE ile yapılmış; seçilmiş model test metrikleri görüldükten
sonra ayarlar değiştirilmemiştir.

### 3.3 Standart modeller ve karşılaştırma adaleti

İki standart mimari kullanılmıştır: ResNet-18 ve MobileNetV3-Small. Her ikisi
de ImageNet-1K V1 ön eğitimli ağırlıklarla başlatılmış, son aşama ve regresyon
başlığı fine-tune edilmiştir. Girdi 64×64'tür; aynı train/validation/test
split'i ve ortak değerlendirme metrikleri kullanılır. Standart modellerin
eğitimi CPU süresini ve enerjisini sınırlandırmak için 2 epoch ile yürütülmüş,
seçilmiş CNN ise validation aramasıyla 10 epoch'a kadar eğitilmiştir. Bu
farklı eğitim bütçesi, hesaplama karşılaştırmasının sınırlamasıdır ve
sonuçlar yorumlanırken belirtilmelidir.

ImageNet ön eğitimini üretmenin tarihsel enerjisi/karbonu bu projede
ölçülmemiştir ve proje toplamlarına dahil değildir; yalnızca bu makinedeki
fine-tuning koşuları kaydedilmiştir.

## 4. Değerlendirme ve ölçüm

Başlıca doğruluk metrikleri MAE (yıl cinsinden), RMSE ve R²'dir. Ek raporlarda
median absolute error ve signed bias da bulunur. Gender (F/M) ve dönem
gruplarına göre MAE hesaplanır. Dönemler `<1930`, `1930–1960`, `1960–1990`,
`1990+` olarak raporlanır; sınır yılları tek bir döneme atanır.

Model profili bir 64×64 görüntü için CPU gecikmesini, model boyutunu,
parametreleri ve hesaplama tahminini içerir. Enerji CodeCarbon ile izlenmiştir.
CPU enerji sayaçları bulunmadığında CodeCarbon güç tüketimini donanım/TDP
bilgilerinden tahmin edebilir; bu nedenle enerji değerleri hassas wattmetre
ölçümü değildir.

Raw `emissions.csv` değiştirilmeden korunmuştur. Tüm 120 kaydın enerji
değerleri sabit CodeCarbon 2025 Türkiye yoğunluğu 474,74 gCO₂e/kWh ile
normalize edilmiştir:

`normalized kgCO2e = energy_consumed (kWh) × 474.74 (g/kWh) / 1000`.

Türkiye varsayımı gerçek makine konumuna göre doğrulanmalıdır. Eski raw
kayıtlarda Kanada olarak görünen 3 geolocation kaydı da türetilmiş normalize
ledger'da aynı açık Türkiye faktörüyle hesaplanmıştır; raw sütunlar korunur.

## 5. Sonuçlar

### 5.1 Ana sabit test karşılaştırması

| Model | Parametre | MFLOPs/girdi | Test MAE (yıl) | RMSE (yıl) | R² | Eğitim enerji (kWh) | Test gecikmesi (ms/görüntü) | Model (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ortalama baseline | 0 | 0,00 | 23,312 | 27,168 | -0,000 | ~0 | 0,00003 | 0 |
| Kendi CNN 64px | 116.233 | 193,987 | 13,838 | 18,588 | 0,532 | 0,001319 | 1,562 | 0,490 |
| Kendi CNN 96px | 116.233 | 436,470 | 13,924 | 18,417 | 0,540 | 0,002498 | 3,026 | 0,490 |
| ResNet-18 | 11.177.025 | 297,720 | 24,614 | 32,743 | -0,453 | 0,000706 | 4,428 | 44,784 |
| MobileNetV3-Small | 1.518.881 | 11,967 | 34,059 | 43,103 | -1,517 | 0,000348 | 23,124 | 6,200 |
| Seçilmiş kendi CNN 64px | 116.233 | 193,987 | **12,781** | **16,989** | **0,609** | 0,002587 | **1,418** | **0,491** |

Seçilmiş CNN baseline MAE'sine göre yaklaşık %45,2 daha düşük MAE sağlamıştır.
Kabul eşiği 13,987 yıl olduğundan 12,781 yıl ile geçmiştir. En iyi standart
model ResNet-18'dir (24,614 yıl); standard-model sınırı 28,306 yıl olduğundan
seçilmiş CNN bu koşulu da geçmiştir. Bu, sabit test split'indeki proje
kabul koşulunu karşılar; tüm olası yearbook dağılımlarında aynı performansı
garanti etmez.

**Şekil 2.** Sabit test MAE–eğitim CO₂ Pareto grafiği:
`yearbook_work/mae_vs_co2_project_v1.png`.

Pareto grafiğindeki x ekseni modelin ölçülen fine-tuning/eğitim karbonunu
kullanır; ImageNet ön eğitim enerjisini kapsamaz. Noktaların proje toplamı
aynı 120-run ledger toplamıdır; model başına eğitim enerjisi ayrı sütunda
karşılaştırılır.

### 5.2 Çözünürlük ablation'ı

96px girdi, 64px'e göre hesaplama tahminini yaklaşık %125 artırmış
(193,99 → 436,47 MFLOPs) ve bu koşudaki eğitim enerjisini yaklaşık %89
artırmıştır (0,001319 → 0,002498 kWh). MAE 13,838'den 13,924 yıla hafifçe
kötüleşmiştir; buna karşılık RMSE 18,588'den 18,417'ye, R² 0,532'den
0,540'a küçük iyileşme göstermiştir. Dolayısıyla daha yüksek çözünürlük
genel/ortalama mutlak hatada yarar göstermemiş, enerji ve gecikme maliyetini
artırmıştır. Bu deney tek ablation'dır; sonuç farklı veri ve ayarlara
genellenmemelidir.

### 5.3 Hata grupları

Seçilmiş CNN'in sabit test grup MAE'leri:

| Grup | MAE (yıl) |
|---|---:|
| F | 12,368 |
| M | 13,158 |
| `<1930` | 20,814 |
| `1930–1960` | 9,675 |
| `1960–1990` | 10,382 |
| `1990+` | 17,503 |

Cinsiyet MAE farkı yaklaşık 0,79 yıldır; dönemler arasında hata belirgin
şekilde değişmektedir. En yüksek hata en eski ve en yeni dönem gruplarındadır.
Bu farklar dönem başına örnek sayısı, görüntü kalitesi ve dönem dağılımı
bağlamında tartışılmalıdır. Grup örnek sayıları ve belirsizlik aralıkları
mevcut özet tabloda bulunmadığından, bunlar ek veriyle doğrulanmadan iddia
edilmemelidir. Cinsiyet MAE farkı tek başına modelin adil/önyargısız olduğunu
kanıtlamaz.

### 5.4 Ek bağımsız holdout

Ana split'te bulunmayan 60 yearbook grubundan 276 görüntülük ek holdout'ta
seçilmiş CNN MAE 9,546 yıl, RMSE 12,050 ve R² 0,528 elde etmiştir. Aynı
holdout'taki mean baseline MAE'si 13,687 yıldır. Ana proje baseline oranı
koşulunun bu split'e uygulanması halinde sınır 8,212 yıl olur ve CNN bu
koşulu **geçmez**. Bu holdout daha küçük ve yalnızca 1930–2009 aralığını
kapsamaktadır; ana 1.341 görüntülük testle doğrudan karşılaştırılamaz.
Sonuç görüldükten sonra bu holdout üzerinde yeni tuning yapılmamıştır.

## 6. Ayak izi ve verimlilik tartışması

Proje boyunca 120 CodeCarbon kaydı için toplam enerji 0,011975 kWh'dir.
Türkiye 2025 şebeke yoğunluğu 474,74 gCO₂e/kWh varsayımıyla türetilmiş toplam
0,005685 kg CO₂e'dir. Bu toplam, yalnızca seçilmiş CNN koşusu değil; kayıtlı
veri hazırlama, baseline, eğitim, değerlendirme, profil ve diğer deney
koşularını da içerir. Enerji CPU üzerinde tahmin edildiği ve ülke faktörü
varsayıldığı için sonuç yaklaşık/koşullu olarak sunulmalıdır.

Uygulanan maliyet azaltma yaklaşımları: küçük kendi CNN'i, 64px ana çözünürlük,
grup/split ve resize cache'i, validation early stopping ve sınırlı sayıda
validation-only tuning denemesi. Profilde seçilmiş CNN 1,418 ms/görüntü
gecikme, 0,491 MB model boyutu ve 1.000 tahmin başına `5,85e-6 kWh`
göstermiştir. Bu tek-makine CPU profili donanım ve yazılım sürümlerine bağlıdır.

96px ablation daha fazla kaynak tüketip MAE'yi iyileştirmemiştir; dolayısıyla
64px çözünürlük daha uygun doğruluk–maliyet dengesi sunmaktadır. Bununla
birlikte, enerji/CO₂ değeri; ölçüm altyapısı, Türkiye konum varsayımı ve
ön eğitim kapsamı belirtilmeden başka çalışmalarla kesin bir yaşam döngüsü
karşılaştırması gibi yorumlanmamalıdır.

**Şekil 3.** Ana sabit test sonuçları ve Pareto front:
`yearbook_work/mae_vs_co2_project_v1.png`.

## 7. Sınırlamalar ve tehditler

1. **Veri kapsamı:** 9.000 görüntülük alt küme tüm arşivi temsil etmeyebilir;
   beş yıllık dönemlere göre örnekleme dağılımı değiştirebilir.
2. **Ek holdout:** 276 görüntü ve 60 grup küçüktür; ana testin yerine geçmez
   ve baseline oranı koşulunu geçmemiştir.
3. **Zamansal performans:** Dönem MAE'leri farklıdır; eski/yeni dönemlerdeki
   hata, tarih tahmini başarısının zamana göre sabit olmadığını gösterir.
4. **Enerji ölçümü:** CPU enerjisi doğrudan fiziksel sayaçtan ölçülmemiş
   olabilir; CodeCarbon tahmini ve sabit şebeke faktörü belirsizlik taşır.
5. **Kapsam:** ImageNet ön eğitim enerjisi ölçülmemiştir. Karşılaştırma yalnızca
   fine-tuning aşamasının ölçülen maliyetlerini kapsar.
6. **Adil eğitim bütçesi:** Seçilmiş CNN 10 epoch'a kadar, standart modeller
   2 epoch eğitilmiştir; aynı split/ölçüm kullanılsa da eğitim bütçeleri eşit
   değildir.
7. **İstatistiksel belirsizlik:** Bu rapor özetinde bootstrap güven aralıkları
   veya tekrarlı seed deneyleri yoktur; küçük farklar kesin üstünlük gibi
   yorumlanmamalıdır.
8. **Lisans ve yüz verisi:** MIT dataset-level listesi atıf/notice ve yüz
   görüntülerine ilişkin etik/mahremiyet değerlendirmesini gereksiz kılmaz.

## 8. Sonuç

Bu çalışma, yearbook portrelerinden yıl tahmini için düşük parametre sayılı
bir CNN'i sıfırdan geliştirmiş, standart ön eğitimli mimarilerle karşılaştırmış
ve doğruluk–hesaplama–enerji dengesi incelemiştir. Sabit paylaşılan testte
seçilmiş CNN 12,781 yıl MAE elde etmiş ve iki proje kabul eşiğini geçmiştir.
Model 116.233 parametreli ve yaklaşık 0,49 MB boyutundadır. 96px ablation
hesaplama/enerji maliyetini artırmış, MAE'yi iyileştirmemiştir.

Bu başarı, küçük ek holdout'ta baseline ratio koşulunun karşılanmadığı gerçeği
ve CPU karbon tahminlerinin belirsizliğiyle birlikte değerlendirilmelidir.
Sonuçlar sınırlı bir deney için umut vericidir; farklı yearbook dönemleri,
veri kaynakları ve donanımlarda aynı performansın korunacağı sonucuna
varılamaz.

## Kaynaklar (doğrulanıp son biçime getirilecek)

1. Yearbook veri kümesinin özgün akademik atfı: **[YAZARLAR/YIL/BAŞLIK/DOI
   BİLGİSİNİ ÖZGÜN KAYNAKTAN DOĞRULA]**.
2. `p-lambda/gradual_domain_adaptation`, README ve Yearbook arşiv referansı:
   <https://github.com/p-lambda/gradual_domain_adaptation>.
3. Wild-Time-Data, “Licenses” bölümü, Yearbook için dataset-level MIT
   listesi: <https://github.com/wistuba/Wild-Time-Data#licenses>.
4. Kendi CNN ve optimizasyon/ölçüm yöntemleri için kullanılan özgün makaleler:
   **[ResNet, MobileNetV3, AdamW, OneCycle ve CodeCarbon kaynaklarını kullanılan
   sürüm ve atıf biçimine göre ekle/doğrula]**.

## Ekler

- **Ek A:** Katman bazında analiz: `yearbook_work/reports/own_cnn_v2_64_layer_table.csv`
  ve `own_cnn_v2_96_layer_table.csv`.
- **Ek B:** Tüm sabit test model sonuçları:
  `yearbook_work/results_project_v1.csv`.
- **Ek C:** Cinsiyet ve dönem MAE tablosu:
  `yearbook_work/group_metrics_project_v1.csv`.
- **Ek D:** Kod, doğrulama komutu, sürümler, karbon ledger'ı ve checkpoint
  için README ile `YearBook_AI_Review.zip`.
- **Ek E:** Seçilmiş checkpoint ve test fingerprint bilgileri:
  `yearbook_work/reports/own_cnn_tune_lr7e-4_e10_locked_test_v1.json` ve
  `acceptance_project_v1.json`.
