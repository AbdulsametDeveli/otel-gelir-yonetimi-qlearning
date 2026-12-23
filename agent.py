"""
agent.py - Otonom Otel Gelir Yöneticisi (Q-Learning ajanı)

Tüm kararlar Q-tablosundan gelir: act() her zaman ε-açgözlü olarak
argmax_a Q(s, a) seçer. Elle yazılmış fiyat ya da overbooking kuralı yoktur.

Kullanılan fikirler ve neden:

 1) DURUM = (gece türü, fiyat savaşı var mı, kalan gün, satılan oda)
    Satılan oda sayısı TAM çözünürlükte (0..75) tutulur, çünkü doğru fiyat
    kapasiteye yaklaşırken hızlı değişir ve overbooking kararı tam orada
    verilir. Bu kadar ince bir durumu öğrenebilmemizi 2. madde sağlar.

 2) KARŞI-OLGUSAL DOLULUK ÇOĞALTMA (counterfactual augmentation)
    Bir gün gelen rezervasyon TALEBİ (info["requests"]) sadece gece türüne,
    güne ve fiyata bağlıdır; o ana kadar kaç oda satıldığına bağlı değildir.
    Dolayısıyla yaşanan tek bir gün, "satılan oda 0, 1, 2, ... 74 olsaydı ne
    olurdu" sorusunun cevabını da verir. Q-güncellemesini bu yüzden tek bir
    durum için değil, aynı gün/fiyat için TÜM doluluk seviyeleri için yaparız.
    Bir gerçek deneyim -> yaklaşık 75 Q-güncellemesi. 4.000 gecelik küçük
    bütçeyi yeterli kılan şey budur.

 3) ZİYARETE BAĞLI ÖĞRENME ORANI
    alpha = max(ALPHA_MIN, 1 / N(s,a)^OMEGA). Az görülen durum-eylem çiftleri
    hızlı öğrenir, çok görülenlerin tahmini oturur ve gürültü azalır.
    (Denemelerde sabit alpha'dan ve yüksek tabandan belirgin şekilde iyiydi.)

 4) GECİKMELİ OVERBOOKING MALİYETİ -> ÖĞRENİLMİŞ SON DEĞER
    Başka otele yönlendirme cezası sadece son günde ortaya çıkar ve çok
    gürültülüdür. Biten her geceden (info) gelmeyen misafir oranını ve
    yönlendirilen misafir başına maliyeti öğreniriz. Gece sonunda N oda
    satılmışsa beklenen ceza, binom dağılımıyla hesaplanıp Bellman hedefinde
    son durumun değeri olarak kullanılır. Böylece ceza, ona sebep olan
    doluluk seviyesine doğrudan bağlanır (potansiyel tabanlı şekillendirme
    fikrine benzer: gürültülü son ödül yerine onun beklenen değeri).

 5) GERİYE DOĞRU GÜNCELLEME + DENEYİM TEKRARI (experience replay)
    Gece bitince günler SONDAN BAŞA doğru güncellenir; böylece son günlerin
    değeri tek geçişte 30. güne kadar yayılır. Biten geceler hafızada saklanır
    ve her gece sonunda rastgele birkaç eski gece de aynı şekilde tekrar
    oynatılır.

 Denenen ama kullanılmayan: Çift Q-öğrenme (Double Q-learning). Veriyi iki
 tabloya böldüğü için özellikle seyrek görülen kongre gecelerinde daha kötü
 sonuç verdi (DOUBLE = True ile tekrar denenebilir).

Keşif: ε-açgözlü. Öğrenme off-policy ve çoğaltılmış olduğu için eğitimde bol
keşif yapılabilir; ε eğitim boyunca 1.0'dan 0.10'a iner, sezonda 0'dır
(ajan sezonda da öğrenmeye devam eder). İlerleme hem gece sayısına hem
geçen süreye göre ölçülür: değerlendirici eğitimi 300 sn'de keserse
(yavaş bilgisayar) ε yine de sezondan önce 0'a inmiş olur.
"""

import math
import random
import time

try:
    from environment import N_ACTIONS
except Exception:                     # dosya tek başına da yüklenebilsin
    N_ACTIONS = 6


class QLearningAgent:
    # ---- hiperparametreler -------------------------------------------------
    GAMMA = 1.0              # 30 günlük sonlu ufuk, gelir indirimlenmez
    OMEGA = 0.65             # alpha = 1 / N^OMEGA
    ALPHA_MIN = 0.005        # alpha'nın alt sınırı
    EPS_START = 1.0          # eğitim başında ε
    EPS_END = 0.10           # eğitim sonunda ε
    EPS_SEASON = 0.0         # puanlanan sezonda ε
    REPLAY_PER_NIGHT = 3     # her gece sonunda tekrar oynatılan eski gece sayısı
    MEMORY = 4000            # hafızada tutulan gece sayısı
    DOUBLE = False           # Çift Q-öğrenme (denendi, kapalı daha iyi)
    WALK_COST_GUESS = 500.0  # hiç yönlendirme görülmeden önceki karamsar tahmin
    TIME_BUDGET = 180.0      # sn; değerlendiricinin 300 sn eğitim sınırının güvenli altı

    def __init__(self, n_actions=N_ACTIONS, train_episodes=4000, seed=0):
        self.n_actions = n_actions
        self.train_episodes = max(1, train_episodes)
        self.rng = random.Random(seed)

        self.gamma = self.GAMMA
        self.epsilon = self.EPS_START
        self.episode = 0
        self._t0 = time.time()             # eğitim süresini ölçmek için

        # Q-tabloları: anahtar (gece türü, savaş, kalan gün) -> satır[satılan oda][eylem]
        # N-tabloları: aynı yapıda ziyaret sayıları (öğrenme oranı için)
        self.qa, self.na = {}, {}
        self.qb, self.nb = {}, {}          # sadece DOUBLE = True iken kullanılır

        # gece sonlarından öğrenilen overbooking bilgisi
        self.sold_total = 0
        self.no_show_total = 0
        self.walk_cost_sum = 0.0
        self.walked_total = 0
        self.capacity = None
        self.limit = None                  # kapasite + overbooking sınırı
        self._terminal = None              # önbellek: satılan oda -> -beklenen ceza

        # alpha(N) tablosu (hız için önceden hesaplanır)
        self._alphas = [1.0]
        n = 1
        while n <= 100000:
            a = n ** -self.OMEGA
            if a <= self.ALPHA_MIN:
                break
            self._alphas.append(a)
            n += 1

        self.current = []                  # şu an satılan gecenin adımları
        self.memory = []                   # biten geceler (deneyim tekrarı)

    # ------------------------------------------------------------------ durum
    def encode_state(self, obs):
        """Gözlemi Q-tablosu durumuna çevirir: (anahtar, satılan oda).

        anahtar = (gece türü, fiyat savaşı var mı, kalan gün)
        Satılan oda ayrı döner, çünkü 2. maddedeki çoğaltma tüm doluluk
        seviyelerini aynı anahtar altında birlikte günceller.
        """
        key = (obs["night_type"], obs["competitor_price_index"] < 1.0, obs["days_left"])
        sold = min(max(obs["rooms_sold"], 0), self.limit)
        return key, sold

    def _setup(self, obs):
        if self.limit is None:
            self.capacity = obs["capacity"]
            self.limit = obs["capacity"] + obs["overbooking_limit"]

    def _rows(self, table, counts, key):
        """Bir anahtarın Q satırlarını döndürür, yoksa sıfırlarla oluşturur."""
        rows = table.get(key)
        if rows is None:
            size = self.limit + 1
            rows = [[0.0] * self.n_actions for _ in range(size)]
            table[key] = rows
            counts[key] = [[0] * self.n_actions for _ in range(size)]
        return rows

    # --------------------------------------------------------------- eylem
    def act(self, obs):
        """ε-açgözlü eylem seçimi."""
        self._setup(obs)
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        key, sold = self.encode_state(obs)
        q = self._rows(self.qa, self.na, key)[sold]
        if self.DOUBLE:
            qb = self._rows(self.qb, self.nb, key)[sold]
            q = [x + y for x, y in zip(q, qb)]
        return q.index(max(q))

    # -------------------------------------------------------------- öğrenme
    def learn(self, obs, action, reward, next_obs, done, info):
        """Adımı kaydeder; gece bitince Bellman güncellemesini sondan başa uygular.

        Kaydedilen: (anahtar, eylem, fiyat, talep). Talep (requests) satış
        sınırıyla kırpılmamış gerçek talep olduğu için her doluluk seviyesinde
        ne olacağını hesaplamamızı sağlar.
        """
        self._setup(obs)
        key, _ = self.encode_state(obs)
        self.current.append((key, action, info["price"] or 0, info["requests"]))

        if done:
            sold_final = obs["rooms_sold"] + info["bookings"]
            self._observe_night_end(info, sold_final)
            for step in reversed(self.current):
                self._update_step(step)

    def _observe_night_end(self, info, sold):
        """Gelmeyen misafir oranı ve yönlendirme maliyeti istatistiklerini günceller."""
        self.sold_total += sold
        self.no_show_total += info.get("no_shows", 0)
        if info.get("walked", 0) > 0:
            self.walk_cost_sum += info["walk_cost"]
            self.walked_total += info["walked"]
        self._terminal = None              # önbelleği yenile

    def _terminal_values(self):
        """Gece sonunda n oda satılmışsa: -(beklenen yönlendirme cezası).

        Gelen misafir sayısı ~ Binom(n, 1 - gelmeme_oranı);
        ceza = maliyet * E[max(0, gelen - kapasite)].
        Oran ve maliyet deneyimden öğrenilir.
        """
        if self._terminal is None:
            q = (self.no_show_total + 1.0) / (self.sold_total + 10.0)
            if self.walked_total:
                cost = self.walk_cost_sum / self.walked_total
            else:
                cost = self.WALK_COST_GUESS
            p = 1.0 - q
            values = []
            for n in range(self.limit + 1):
                expected_walked = 0.0
                for k in range(self.capacity + 1, n + 1):
                    expected_walked += math.comb(n, k) * p ** k * q ** (n - k) * (k - self.capacity)
                values.append(-cost * expected_walked)
            self._terminal = values
        return self._terminal

    def _update_step(self, step):
        """Bir günün Q-öğrenme güncellemesini TÜM doluluk seviyelerine uygular.

        Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
        """
        key, action, price, requests = step
        nt, war, days_left = key
        limit = self.limit
        terminal = self._terminal_values()

        if not self.DOUBLE:
            q_up, n_up, q_ev, n_ev = self.qa, self.na, self.qa, self.na
        elif self.rng.random() < 0.5:      # Çift Q: A'yı güncelle, hedefi B ile değerle
            q_up, n_up, q_ev, n_ev = self.qa, self.na, self.qb, self.nb
        else:
            q_up, n_up, q_ev, n_ev = self.qb, self.nb, self.qa, self.na
        rows = self._rows(q_up, n_up, key)
        counts = n_up[key]

        last_day = days_left <= 1
        if not last_day:
            next_key = (nt, war, days_left - 1)
            next_up = self._rows(q_up, n_up, next_key)
            next_ev = self._rows(q_ev, n_ev, next_key)

        gamma, a_min = self.gamma, self.ALPHA_MIN
        alphas = self._alphas
        n_alpha = len(alphas)
        for sold in range(limit):
            # bu doluluk seviyesinde aynı talep ne kadar satış getirirdi?
            booked = requests if requests < limit - sold else limit - sold
            sold_next = sold + booked
            r = price * booked
            if last_day or sold_next >= limit:          # gece geldi: son değer = -ceza
                target = r + gamma * terminal[sold_next]
            else:                                       # Bellman: r + max Q(s', .)
                row = next_up[sold_next]
                target = r + gamma * next_ev[sold_next][row.index(max(row))]
            cnt = counts[sold]
            c = cnt[action] + 1
            cnt[action] = c
            alpha = alphas[c] if c < n_alpha else a_min
            q = rows[sold]
            q[action] += alpha * (target - q[action])

    def end_episode(self):
        """Her geceden sonra: geceyi hafızaya al, eski geceleri tekrar oynat, ε'yi azalt."""
        night = self.current
        self.current = []
        if night:
            self.memory.append(night)
            if len(self.memory) > self.MEMORY:
                self.memory.pop(self.rng.randrange(len(self.memory)))
            for _ in range(self.REPLAY_PER_NIGHT):
                old = self.memory[self.rng.randrange(len(self.memory))]
                for step in reversed(old):
                    self._update_step(step)

        self.episode += 1
        # İlerleme = gece sayısı ya da geçen süre, hangisi öndeyse.
        # Değerlendirici eğitimi 300 sn'de keser; yavaş bir bilgisayarda
        # eğitim erken biterse ε yüksek kalmasın diye süre de hesaba katılır.
        progress = max(self.episode / self.train_episodes,
                       (time.time() - self._t0) / self.TIME_BUDGET)
        if progress < 1.0:
            self.epsilon = self.EPS_START + (self.EPS_END - self.EPS_START) * progress
        else:
            self.epsilon = self.EPS_SEASON
