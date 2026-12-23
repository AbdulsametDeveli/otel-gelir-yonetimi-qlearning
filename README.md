# Q-Learning ile Otel Gelir Yönetimi

60 odalı bir otelin oda fiyatlarını ve fazla rezervasyon (overbooking) miktarını
gün gün belirleyen **tablo tabanlı Q-Learning** ajanı. Ajan talebi, gelmeyen
misafir oranını ve tazminat maliyetini önceden bilmez; hepsini 4.000 simüle
gecelik deneyimden öğrenir. Sadece Python standart kütüphanesi kullanılır.

## Sonuçlar

Alıştırma pazarı, 3 farklı tohum, her birinde 60 gecelik sezon. Puan ölçeğinde
**0** sabit fiyat kuralına, **100** pazarı tamamen bilen optimum stratejiye
(dinamik programlama) karşılık gelir.

| Strateji | Puan | Optimum gelirin yüzdesi |
|---|---|---|
| Optimum (tam bilgi) | 100 | %100 |
| Bu pazara elle ayarlanmış kurallar | 90,2 | %98,1 |
| **Q-Learning ajanı** | **83,6** | **%96,8** |
| Sabit fiyat | 0 | %80,4 |
| Eğitilmemiş ajan | -83,0 | %64,1 |

| Bölüm | Ajan | Elle ayarlanmış kurallar |
|---|---|---|
| Fiyat savaşından önce | 84,8 | 85,0 |
| Fiyat savaşı sırasında | 82,7 | 94,5 |
| Hafta içi | 83,2 | 95,4 |
| Hafta sonu | **88,7** | 79,1 |
| Kongre | 66,2 | 97,4 |

- Ajan, pazar hakkında hiçbir ön bilgi olmadan optimum gelirin %96,8'ine ulaşıyor
  ve hafta sonlarında elle ayarlanmış kuralları geçiyor.
- Gece başına yönlendirilen misafir sayısı (0,11) optimum stratejiyle aynı:
  fazla rezervasyonun ne kadar güvenli olduğunu öğrenmiş durumda.
- En zayıf olduğu yer **kongre geceleri**. Eğitim gecelerinin yalnızca %15'i
  kongre olduğu için bu durumlar için daha az deneyim birikiyor.

## Problem

Her gecenin satışı 30 gün önceden açılır. Tatil misafirleri erken gelir ve fiyata
duyarlıdır, iş seyahati misafirleri geç gelir ve daha fazla öder. Ucuza erken
satılan oda sonradan pahalıya satılamaz, boş kalan oda ise kayıptır. Bazı
misafirler gelmediği için 15 odaya kadar fazla satış yapılabilir, ama açıkta kalan
her misafir için yüksek tazminat ödenir. Sezonun ortasında rakip bir otel fiyat
savaşı başlatır.

| Eylem | Anlamı |
|---|---|
| 0–4 | 70, 100, 140, 190 veya 250 € fiyatla sat |
| 5 | O gün satışı kapat |

## Yöntem

1. **Durum.** (gece türü, fiyat savaşı, kalan gün, satılan oda). Satılan oda tam
   çözünürlükte tutulur, çünkü doğru karar kapasiteye yaklaşırken hızla değişir.
2. **Karşı-olgusal güncelleme.** Bir günün talebi o ana kadar satılan oda sayısına
   bağlı değildir. Bu yüzden yaşanan tek bir gün bütün doluluk seviyelerini
   birden günceller: bir deneyim yaklaşık 75 Q-güncellemesi eder.
3. **Azalan öğrenme oranı.** `alpha = max(0.005, 1 / N(s,a)^0.65)`. Az görülen
   durumlar hızlı öğrenilir, çok görülenlerde gürültü azalır.
4. **Gecikmeli tazminat maliyeti.** Gelmeme oranı ve misafir başına maliyet
   deneyimden tahmin edilir. Beklenen ceza binom dağılımıyla hesaplanıp Bellman
   hedefinde son durumun değeri olarak kullanılır.
5. **Sondan başa güncelleme ve deneyim tekrarı.** Gece bitince günler tersten
   işlenir, ardından hafızadan rastgele 3 eski gece tekrar oynatılır.
6. **Keşif.** ε eğitim boyunca 1,0'dan 0,10'a iner, sezonda 0'dır. Ajan sezon
   boyunca öğrenmeye devam eder.

Double Q-Learning de denendi, ancak veriyi iki tabloya böldüğü için seyrek görülen
kongre gecelerinde daha kötü sonuç verdi. `DOUBLE = True` ile açılabilir.

## Çalıştırma

Python 3.9 veya üzeri yeterlidir, ek kurulum gerekmez.

```bash
python evaluate.py --seeds 1              # hızlı deneme, tek tohum
python evaluate.py                        # tam değerlendirme, 3 tohum
python evaluate.py --json results.json    # sonuçları dosyaya yaz
```

## Proje yapısı

```
agent.py                       Q-Learning ajanı
environment.py                 otel ve talep simülatörü
optimal.py                     dinamik programlama ile optimum strateji
baselines.py                   sabit fiyat ve elle ayarlanmış kurallar
evaluate.py                    eğitim, sezon ve puanlama
agent_runner.py                ajanı simülatörden ayrı süreçte çalıştırır
configs/practice_config.json   alıştırma pazarının parametreleri
```

## Hakkında

Karar Vermenin Temelleri dersinin bireysel proje ödevi olarak hazırlandı.
`agent.py` bu projede geliştirildi. Simülatör, karşılaştırma stratejileri ve
değerlendirme betiği ders kapsamında verildi.
