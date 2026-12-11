import tkinter as tk
import threading
import time
import math
import cv2
import mediapipe as mp

# --- 3 FİZİK TEDAVİ HAREKETİ ---
HAREKETLER = [
    {
        "ad": "1. Hareket: Kök Eklem (Masa)",
        "aciklama": "4 parmak tamamen düz, sadece kök eklemleri 90° bük ve düzelt.",
        "hedef_mcp": 90,   # Kök eklem bükülme açısı (derece)
        "hedef_pip": 0,    # Orta eklem düz
        "hedef_dip": 0,    # Uç eklem düz
        "aktif_eklemler": {"mcp"},
        "periyot": 5.5,
    },
    {
        "ad": "2. Hareket: Pençe (Uç İki Eklem)",
        "aciklama": "Kök eklem düz kalsın, sadece uçtaki iki eklemi pençe gibi kıvır.",
        "hedef_mcp": 0,    # Kök eklem düz
        "hedef_pip": 85,   # Orta eklem bükülü
        "hedef_dip": 75,   # Uç eklem bükülü
        "aktif_eklemler": {"pip", "dip"},
        "periyot": 4.0,
    },
    {
        "ad": "3. Hareket: Tam Yumruk",
        "aciklama": "El tamamen düz başlasın, tüm eklemleri kapatıp yumruk yap.",
        "hedef_mcp": 90,   # Tüm eklemler kapalı
        "hedef_pip": 100,
        "hedef_dip": 80,
        "aktif_eklemler": {"mcp", "pip", "dip"},
        "periyot": 4.8,
    },
]

# MediaPipe 21 eklem bağlantısı (kemikler)
EL_BAGLANTILARI = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Başparmak
    (0, 5), (5, 6), (6, 7), (7, 8),        # İşaret
    (0, 9), (9, 10), (10, 11), (11, 12),   # Orta
    (0, 13), (13, 14), (14, 15), (15, 16), # Yüzük
    (0, 17), (17, 18), (18, 19), (19, 20), # Serçe
    (5, 9), (9, 13), (13, 17),             # Avuç içi bağlantısı
]

# --- THREAD PAYLAŞIM VERİLERİ ---
calisiyor = True
veri_kilidi = threading.Lock()
kamera_verisi = {
    "el_var": False,
    "noktalar": [],
    "mcp_aci": 180.0,
    "pip_aci": 180.0,
    "durum": "Kamera başlatılıyor...",
}

aktif_indeks = 0
tekrar_sayisi = 0
tekrara_hazir = True
dogru_baslangic = None


def uc_nokta_aci(a, b, c):
    """a-b-c ekleminin 3 boyutlu açısını derece cinsinden hesaplar (düz = ~180°)."""
    v1 = (a.x - b.x, a.y - b.y, a.z - b.z)
    v2 = (c.x - b.x, c.y - b.y, c.z - b.z)
    ic_carpim = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
    uzunluk1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2) + 1e-6
    uzunluk2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2) + 1e-6
    kosinus = max(-1.0, min(1.0, ic_carpim / (uzunluk1 * uzunluk2)))
    return math.degrees(math.acos(kosinus))


def kamera_dinle_thread():
    """Arka planda çalışan Thread: Kamerayı okur, MediaPipe ile 21 eklemi bulur."""
    global calisiyor

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        with veri_kilidi:
            kamera_verisi["durum"] = "Kamera bulunamadı (Sadece rehber animasyon aktif)"
        return

    mp_hands = mp.solutions.hands
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    ) as hands:
        with veri_kilidi:
            kamera_verisi["durum"] = "Kamera aktif — Elini kameraya göster"

        while calisiyor:
            ok, kare = cap.read()
            if not ok:
                time.sleep(0.03)
                continue

            # Ayna görüntüsü ve RGB dönüşümü
            kare = cv2.flip(kare, 1)
            rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            sonuc = hands.process(rgb)

            if sonuc.multi_hand_landmarks:
                lm = sonuc.multi_hand_landmarks[0].landmark
                noktalar = [(p.x, p.y) for p in lm]

                # 4 parmağın kök (MCP) ve orta (PIP) eklem açılarının ortalaması
                parmaklar = [(5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)]
                mcp_list = [uc_nokta_aci(lm[0], lm[m], lm[p]) for m, p, _ in parmaklar]
                pip_list = [uc_nokta_aci(lm[m], lm[p], lm[d]) for m, p, d in parmaklar]

                mcp_ort = sum(mcp_list) / len(mcp_list)
                pip_ort = sum(pip_list) / len(pip_list)

                with veri_kilidi:
                    kamera_verisi["el_var"] = True
                    kamera_verisi["noktalar"] = noktalar
                    kamera_verisi["mcp_aci"] = mcp_ort
                    kamera_verisi["pip_aci"] = pip_ort
                    kamera_verisi["durum"] = "El algılandı (Canlı takip aktif)"
            else:
                with veri_kilidi:
                    kamera_verisi["el_var"] = False
                    kamera_verisi["noktalar"] = []
                    kamera_verisi["durum"] = "Kamera aktif — Elini kameraya göster"

            time.sleep(0.01)

    cap.release()


def animasyon_fazi(periyot):
    """0 -> 1 (bükül), bekle, 1 -> 0 (düzel), bekle şeklinde yumuşak döngü üretir."""
    t = (time.time() % periyot) / periyot
    if t < 0.25:
        return 0.5 * (1.0 - math.cos(math.pi * (t / 0.25)))
    elif t < 0.60:
        return 1.0
    elif t < 0.85:
        return 0.5 * (1.0 + math.cos(math.pi * ((t - 0.60) / 0.25)))
    else:
        return 0.0


def hareket_dogru_mu(indeks, mcp_aci, pip_aci):
    """Kameradan ölçülen açılara göre seçili hareketin yapılıp yapılmadığını kontrol eder."""
    if indeks == 0:    # 1. Hareket: Kök eklem bükülü, üst eklemler düz
        return mcp_aci < 138 and pip_aci > 145
    elif indeks == 1:  # 2. Hareket: Kök eklem düz, üst eklemler pençe gibi bükülü
        return mcp_aci > 140 and pip_aci < 138
    else:              # 3. Hareket: Tam yumruk (hepsi kapalı)
        return mcp_aci < 138 and pip_aci < 125


def rehber_el_ciz(hareket):
    """Canvas'ın sol tarafına videolardaki yandan görünümlü eklem noktalı rehber eli çizer."""
    faz = animasyon_fazi(hareket["periyot"])
    mcp_rad = math.radians(hareket["hedef_mcp"] * faz)
    pip_rad = math.radians(hareket["hedef_pip"] * faz)
    dip_rad = math.radians(hareket["hedef_dip"] * faz)
    aktif = hareket["aktif_eklemler"]

    bx, by = 225, 365  # Bilek başlangıç noktası
    # Önkol çizgisi
    tuval.create_line(bx, by + 65, bx, by, fill="#475569", width=10, capstyle=tk.ROUND)

    # 4 parmağı derinlik hissiyle arkadan öne çiz (Serçe -> Yüzük -> Orta -> İşaret)
    parmak_ayarlari = [
        (-12, 0.84, "#334155"),
        (-6,  0.94, "#475569"),
        (0,   1.02, "#64748b"),
        (6,   0.96, "#38bdf8"),  # En öndeki işaret parmağı belirgin
    ]

    for dx, olcek, renk in parmak_ayarlari:
        # Avuç içi (Bilek -> Kök Eklem MCP)
        mx = bx + dx
        my = by - 95 * olcek
        tuval.create_line(bx, by, mx, my, fill=renk, width=4, capstyle=tk.ROUND)

        # 1. Kemik: MCP -> PIP
        a1 = -math.pi / 2 - mcp_rad
        px = mx + (56 * olcek) * math.cos(a1)
        py = my + (56 * olcek) * math.sin(a1)
        tuval.create_line(mx, my, px, py, fill=renk, width=4, capstyle=tk.ROUND)

        # 2. Kemik: PIP -> DIP
        a2 = a1 - pip_rad
        dx2 = px + (40 * olcek) * math.cos(a2)
        dy2 = py + (40 * olcek) * math.sin(a2)
        tuval.create_line(px, py, dx2, dy2, fill=renk, width=3.5, capstyle=tk.ROUND)

        # 3. Kemik: DIP -> Parmak Ucu (TIP)
        a3 = a2 - dip_rad
        tx = dx2 + (28 * olcek) * math.cos(a3)
        ty = dy2 + (28 * olcek) * math.sin(a3)
        tuval.create_line(dx2, dy2, tx, ty, fill=renk, width=3, capstyle=tk.ROUND)

        # En öndeki parmağın eklem noktalarını belirgin çiz (aktif eklemler sarı yanar)
        if dx == 6:
            nokta_listesi = [
                (mx, my, "#f59e0b" if "mcp" in aktif else "#e2e8f0", 6),
                (px, py, "#f59e0b" if "pip" in aktif else "#e2e8f0", 5.5),
                (dx2, dy2, "#f59e0b" if "dip" in aktif else "#e2e8f0", 5),
                (tx, ty, "#38bdf8", 4.5),
            ]
            for nx, ny, n_renk, r in nokta_listesi:
                tuval.create_oval(nx - r, ny - r, nx + r, ny + r, fill=n_renk, outline="#0f172a", width=1.5)

    # Başparmak (videolardaki gibi sol önde)
    bas_buk = math.radians(15 * faz if aktif_indeks == 2 else 4 * faz)
    t1x, t1y = bx - 22, by - 36
    t2x = t1x + 36 * math.cos(-math.pi * 0.62 + bas_buk)
    t2y = t1y + 36 * math.sin(-math.pi * 0.62 + bas_buk)
    t3x = t2x + 28 * math.cos(-math.pi * 0.54 + bas_buk * 1.4)
    t3y = t2y + 28 * math.sin(-math.pi * 0.54 + bas_buk * 1.4)

    tuval.create_line(bx, by, t1x, t1y, t2x, t2y, t3x, t3y, fill="#94a3b8", width=4.5, capstyle=tk.ROUND, joinstyle=tk.ROUND)
    for nx, ny in [(bx, by), (t1x, t1y), (t2x, t2y), (t3x, t3y)]:
        tuval.create_oval(nx - 4.5, ny - 4.5, nx + 4.5, ny + 4.5, fill="#cbd5e1", outline="#0f172a")

    tuval.create_text(185, 32, text="REHBER ANİMASYON", fill="#38bdf8", font=("Segoe UI", 11, "bold"))
    tuval.create_text(185, 452, text="Sarı noktalar: Hareket eden eklemler", fill="#f59e0b", font=("Segoe UI", 9))


def canli_el_ciz(noktalar, dogru_mu):
    """Canvas'ın sağ tarafına kameradan okunan 21 eklem noktalı canlı eli çizer."""
    tuval.create_text(565, 32, text="SENİN ELİN (CANLI)", fill="#22c55e" if dogru_mu else "#e2e8f0", font=("Segoe UI", 11, "bold"))

    if not noktalar:
        tuval.create_text(
            565, 235,
            text="Elini kameraya göster\n\n(İpucu: Elini kameraya hafif açılı\nyandan tutarsan 4 parmak da net okunur)",
            fill="#64748b",
            font=("Segoe UI", 11),
            justify="center",
        )
        return

    # 1:1 oranlı çizim kutusu (el yamulmasın)
    kutu_x, kutu_y, boyut = 385, 60, 360
    ekran_noktalari = [(kutu_x + x * boyut, kutu_y + y * boyut) for x, y in noktalar]

    kemik_rengi = "#22c55e" if dogru_mu else "#38bdf8"
    eklem_rengi = "#86efac" if dogru_mu else "#f8fafc"

    # Kemik çizgileri
    for i, j in EL_BAGLANTILARI:
        x1, y1 = ekran_noktalari[i]
        x2, y2 = ekran_noktalari[j]
        tuval.create_line(x1, y1, x2, y2, fill=kemik_rengi, width=4, capstyle=tk.ROUND)

    # 21 Eklem noktası
    for idx, (x, y) in enumerate(ekran_noktalari):
        r = 6.5 if idx in (0, 5, 9, 13, 17) else 5
        renk = "#facc15" if idx in (4, 8, 12, 16, 20) and not dogru_mu else eklem_rengi
        tuval.create_oval(x - r, y - r, x + r, y + r, fill=renk, outline="#0f172a", width=1.5)


def sonraki_hareket():
    """İlerle butonuna basılınca sonraki harekete geçer, 3'ten sonra başa döner."""
    global aktif_indeks, tekrar_sayisi, tekrara_hazir, dogru_baslangic
    aktif_indeks = (aktif_indeks + 1) % len(HAREKETLER)
    tekrar_sayisi = 0
    tekrara_hazir = True
    dogru_baslangic = None
    arayuz_basliklarini_guncelle()


def arayuz_basliklarini_guncelle():
    h = HAREKETLER[aktif_indeks]
    baslik_etiketi.config(text=h["ad"])
    aciklama_etiketi.config(text=h["aciklama"])
    if aktif_indeks == len(HAREKETLER) - 1:
        ilerle_butonu.config(text="Baştan Başla (1. Hareket) ↺")
    else:
        ilerle_butonu.config(text=f"İlerle ({aktif_indeks + 2}. Harekete Geç) ▶")


def ekran_guncelle():
    """Tkinter ana döngüsü: Thread'in doldurduğu veriyi 30 FPS ile ekrana çizer."""
    global tekrar_sayisi, tekrara_hazir, dogru_baslangic

    if not calisiyor:
        return

    with veri_kilidi:
        el_var = kamera_verisi["el_var"]
        noktalar = list(kamera_verisi["noktalar"])
        mcp_aci = kamera_verisi["mcp_aci"]
        pip_aci = kamera_verisi["pip_aci"]
        durum = kamera_verisi["durum"]

    hareket = HAREKETLER[aktif_indeks]
    dogru_mu = el_var and hareket_dogru_mu(aktif_indeks, mcp_aci, pip_aci)

    # Tekrar sayacı mantığı: Doğru pozisyonda 0.4 sn tutunca 1 tekrar sayar, el açılınca yeni tekrara hazır olur
    if el_var:
        if dogru_mu:
            if dogru_baslangic is None:
                dogru_baslangic = time.time()
            elif tekrara_hazir and (time.time() - dogru_baslangic) >= 0.4:
                tekrar_sayisi += 1
                tekrara_hazir = False
        else:
            dogru_baslangic = None
            if mcp_aci > 148 and pip_aci > 148:
                tekrara_hazir = True

    # Tek Canvas'ı temizleyip yeniden çiz
    tuval.delete("all")
    # İnce orta ayırıcı çizgi
    tuval.create_line(365, 25, 365, 455, fill="#1e293b", dash=(5, 5), width=2)

    rehber_el_ciz(hareket)
    canli_el_ciz(noktalar, dogru_mu)

    # Canlı geri bildirim metni
    if dogru_mu:
        tuval.create_text(565, 445, text="HARİKA! Hareket Doğru Algılandı ✓", fill="#22c55e", font=("Segoe UI", 12, "bold"))
    elif el_var:
        tuval.create_text(
            565, 445,
            text=f"Kök Eklem: {int(mcp_aci)}°   |   Orta Eklem: {int(pip_aci)}°",
            fill="#94a3b8",
            font=("Segoe UI", 10),
        )

    tekrar_etiketi.config(text=f"Tekrar: {tekrar_sayisi}")
    durum_etiketi.config(text=f"Thread Durumu: {durum}")

    pencere.after(30, ekran_guncelle)


def kapatirken():
    global calisiyor
    calisiyor = False
    pencere.destroy()


# --- TKINTER PENCERESİ ---
pencere = tk.Tk()
pencere.title("Fizik Tedavi El Egzersiz Takibi (Tkinter + Thread)")
pencere.geometry("800x615")
pencere.configure(bg="#0b1120")
pencere.protocol("WM_DELETE_WINDOW", kapatirken)

baslik_etiketi = tk.Label(pencere, text="", bg="#0b1120", fg="#f8fafc", font=("Segoe UI", 16, "bold"))
baslik_etiketi.pack(pady=(12, 2))

aciklama_etiketi = tk.Label(pencere, text="", bg="#0b1120", fg="#94a3b8", font=("Segoe UI", 10))
aciklama_etiketi.pack(pady=(0, 8))

# Tek ekran çizim alanı
tuval = tk.Canvas(pencere, width=760, height=470, bg="#0f172a", highlightthickness=1, highlightbackground="#1e293b")
tuval.pack(padx=20)

# Alt kontrol çubuğu
alt_cerceve = tk.Frame(pencere, bg="#0b1120")
alt_cerceve.pack(fill="x", padx=24, pady=12)

tekrar_etiketi = tk.Label(alt_cerceve, text="Tekrar: 0", bg="#0b1120", fg="#22c55e", font=("Segoe UI", 13, "bold"))
tekrar_etiketi.pack(side="left")

ilerle_butonu = tk.Button(
    alt_cerceve,
    text="",
    command=sonraki_hareket,
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    activeforeground="white",
    font=("Segoe UI", 11, "bold"),
    padx=18,
    pady=6,
    relief="flat",
    cursor="hand2",
)
ilerle_butonu.pack(side="right")

durum_etiketi = tk.Label(alt_cerceve, text="", bg="#0b1120", fg="#64748b", font=("Segoe UI", 9))
durum_etiketi.pack(side="left", padx=20)

arayuz_basliklarini_guncelle()

# Kamera ve yapay zeka okumasını ayrı Thread'de başlat
kamera_thread = threading.Thread(target=kamera_dinle_thread, daemon=True)
kamera_thread.start()

# Ekran güncellemesini başlat
ekran_guncelle()
pencere.mainloop()