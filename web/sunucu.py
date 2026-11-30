# TurbofanDSS — Hafif Python Web Sunucusu, JSON API ve Groq KDS Asistanı
# Standart Python kütüphanesi (ThreadingHTTPServer + urllib.request) ile ek sunucu/HTTP paketi gerektirmeden çalışır.

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib

PROJE_KLASORU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJE_KLASORU not in sys.path:
    sys.path.insert(0, PROJE_KLASORU)

from core.bakim_muhendisi_teshis import ariza_teshisi_yap
from core.filo_komutani_karar import filo_karar_analizi_yap
from core.model_egitimi import ALGORITMA_BILGILERI, dort_modeli_egit_ve_karsilastir, tek_model_egit
from core.omur_tahmini import (
    MODEL_KLASORU,
    en_onemli_sensorleri_getir,
    filoyu_skorla,
    modeli_egit_veya_yukle,
    tek_ucak_skorla,
)
from core.pilot_yakit_simulasyonu import pilot_simulasyonu_calistir
from core.veri_yukleyici import GORUNUR_ISIMLER, filo_son_durumu_getir

WEB_KLASORU = os.path.dirname(os.path.abspath(__file__))
HTML_YOLU = os.path.join(WEB_KLASORU, "index.html")
VENDOR_KLASORU = os.path.join(WEB_KLASORU, "vendor")
ENV_YOLU = os.path.join(PROJE_KLASORU, ".env")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GROQ_TERCIH_SIRASI = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
GROQ_MODEL = "openai/gpt-oss-120b"

TREND_SENSORLERI = [
    "ana_sikistirici_basinci",
    "egzoz_turbin_sicakligi",
    "dis_ic_hava_orani",
    "yakit_verim_orani",
    "on_pervane_hizi_rpm",
    "motor_basinc_orani",
    "sogutma_havasi_isi_yuku",
    "ana_sikistirici_sicakligi",
]

DURUM_KILIDI = threading.Lock()
DURUM = {
    "model_paketi": None,
    "train_df": None,
    "test_df": None,
    "filo_ham": None,
    "bootstrap": None,
    "ucak_haritasi": {},
    "profil_liderleri": {},
    "groq_api_key": "",
    "groq_model": GROQ_MODEL,
}


def _groq_aktif_model_bul(api_key):
    """Groq hesabında gerçekten aktif olan en iyi sohbet modelini otomatik seçer."""
    if not api_key:
        return GROQ_MODEL
    try:
        req = urllib.request.Request(
            GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "TurbofanDSS/1.0"},
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            mevcut = {m["id"] for m in json.loads(r.read().decode("utf-8")).get("data", []) if "id" in m}
        for aday in GROQ_TERCIH_SIRASI:
            if aday in mevcut:
                return aday
        for mid in sorted(mevcut):
            if not any(b in mid.lower() for b in ("whisper", "guard", "tts", "orpheus", "embed", "vision")):
                return mid
    except Exception:
        pass
    return GROQ_MODEL


def _env_anahtar_yukle():
    """Önce sistem ortam değişkeninden, yoksa proje kökündeki yerel .env dosyasından GROQ_API_KEY okur."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    if os.path.exists(ENV_YOLU):
        try:
            with open(ENV_YOLU, "r", encoding="utf-8") as f:
                for satir in f:
                    s = satir.strip()
                    if s.startswith("GROQ_API_KEY="):
                        val = s.split("=", 1)[1].strip().strip('"').strip("'")
                        if val:
                            return val
        except Exception:
            pass
    return ""


def _env_anahtar_kaydet(yeni_anahtar):
    temiz = (yeni_anahtar or "").strip()
    DURUM["groq_api_key"] = temiz
    if temiz:
        with open(ENV_YOLU, "w", encoding="utf-8") as f:
            f.write(f"GROQ_API_KEY={temiz}\n")
    elif os.path.exists(ENV_YOLU):
        try:
            os.remove(ENV_YOLU)
        except Exception:
            pass


def _durumu_hazirla(model_paketi):
    """Aktif yapay zeka modeli ile 100 test uçağını ön-skorlar ve arayüz önbelleğini oluşturur."""
    filo_ham = DURUM["filo_ham"]
    skorlu = filoyu_skorla(filo_ham, model_paketi)
    sensorler = model_paketi["sensorler"]
    saglikli_ist = model_paketi["saglikli_istatistik"]

    # 3 Görev profilinin liderlerini ön-hesapla (AI KDS bağlamı için)
    liderler = {}
    for p_kod in ("dengeli", "kritik_gorev", "uzun_menzil"):
        s_df, agr, cr, _ = filo_karar_analizi_yap(skorlu, p_kod)
        ilk5 = [
            {
                "ucak_id": int(r["ucak_id"]),
                "topsis": float(r["topsis_skor"]),
                "saglik": float(r["saglik_skoru"]),
                "omur": float(r["tahmini_kalan_omur"]),
                "yakit": float(r["yakit_verimlilik_skoru"]),
            }
            for _, r in s_df.head(5).iterrows()
        ]
        liderler[p_kod] = {"cr": cr, "agirliklar": agr, "ilk5": ilk5}
    DURUM["profil_liderleri"] = liderler

    filo_listesi = []
    ucak_haritasi = {}
    for _, s in skorlu.iterrows():
        uid = int(s["ucak_id"])
        s_dict = {k: round(float(s[k]), 4) for k in sensorler}
        rapor = ariza_teshisi_yap(
            ucak_id=uid,
            sensor_sozlugu=s_dict,
            tahmini_kalan_omur=float(s["tahmini_kalan_omur"]),
            saglik_skoru=float(s["saglik_skoru"]),
            saglikli_istatistik=saglikli_ist,
            ucus_sayisi=int(s["ucus_sayisi"]),
        )
        kok0 = rapor["kok_nedenler"][0]["alt_sistem"] if rapor["kok_nedenler"] else "Sağlıklı"
        if "Pervane" in kok0 or "Fan" in kok0:
            ariza_tipi, ariza_etiketi = "fan", "Ön Pervane (Fan)"
        elif "Sıkıştırıcı" in kok0 or "HPC" in kok0:
            ariza_tipi, ariza_etiketi = "hpc", "Ana Sıkıştırıcı (HPC)"
        else:
            ariza_tipi, ariza_etiketi = "saglikli", "Sağlıklı"

        kayit = {
            "ucak_id": uid,
            "ucus_sayisi": int(s["ucus_sayisi"]),
            "kalan_ucus_omru": int(s["kalan_ucus_omru"]),
            "tahmini_kalan_omur": float(s["tahmini_kalan_omur"]),
            "saglik_skoru": float(s["saglik_skoru"]),
            "yakit_verimlilik_skoru": float(s["yakit_verimlilik_skoru"]),
            "termal_denge_skoru": float(s["termal_denge_skoru"]),
            "ariza_tipi": ariza_tipi,
            "ariza_etiketi": ariza_etiketi,
            "bakim_oncelik_puani": rapor["bakim_oncelik_puani"],
            "bakim_aciliyeti": rapor["bakim_aciliyeti"],
            "teshis": rapor,
            "sensorler": s_dict,
        }
        filo_listesi.append(kayit)
        ucak_haritasi[uid] = kayit

    onem_df = en_onemli_sensorleri_getir(model_paketi, ilk_kac=16)
    sensor_onemleri = [
        {
            "sensor_kodu": str(r["sensor_kodu"]),
            "sensor_adi": str(r["sensor_adi"]),
            "onem_yuzdesi": round(float(r["onem_yuzdesi"]), 2),
        }
        for _, r in onem_df.iterrows()
    ]

    def _model_ad_duzelt(satir):
        d = dict(satir or {})
        kod = d.get("algoritma_kodu")
        if kod in ALGORITMA_BILGILERI:
            d["algoritma"] = ALGORITMA_BILGILERI[kod]["ad"]
            d["kisa_ad"] = ALGORITMA_BILGILERI[kod]["kisa_ad"]
        return d

    m = _model_ad_duzelt(model_paketi.get("metrikler", {}))
    ham_karsilastirma = model_paketi.get("karsilastirma_tablosu") or [m]
    karsilastirma = [_model_ad_duzelt(row) for row in ham_karsilastirma]
    aktif_kod = model_paketi.get("algoritma_kodu")
    aktif_ad = ALGORITMA_BILGILERI.get(aktif_kod, {}).get("ad", model_paketi.get("algoritma"))
    noktalar = model_paketi.get("karsilastirma_noktalari") or [
        {
            "ucak_id": f["ucak_id"],
            "gercek_omur": f["kalan_ucus_omru"],
            "tahmini_omur": f["tahmini_kalan_omur"],
            "hata": round(abs(f["kalan_ucus_omru"] - f["tahmini_kalan_omur"]), 1),
        }
        for f in filo_listesi
    ]

    DURUM["model_paketi"] = model_paketi
    DURUM["ucak_haritasi"] = ucak_haritasi
    DURUM["bootstrap"] = {
        "model": {
            "algoritma": aktif_ad,
            "algoritma_kodu": aktif_kod,
            "senaryo": model_paketi.get("senaryo", "FD003"),
            "metrikler": m,
            "karsilastirma_tablosu": karsilastirma,
            "karsilastirma_noktalari": noktalar,
            "sensor_onemleri": sensor_onemleri,
            "sensorler": sensorler,
            "saglikli_istatistik": saglikli_ist,
            "gorunur_isimler": {k: GORUNUR_ISIMLER.get(k, k) for k in sensorler},
            "algoritma_bilgileri": ALGORITMA_BILGILERI,
        },
        "filo": filo_listesi,
        "groq_aktif": bool(DURUM["groq_api_key"]),
        "groq_model": DURUM["groq_model"],
    }


def _ucak_gecmisi_getir(ucak_id):
    """Belirli bir test uçağının 1. uçuşundan son uçuşuna kadar tüm sensör zaman serisini döndürür."""
    with DURUM_KILIDI:
        test_df = DURUM["test_df"]
        mp = DURUM["model_paketi"]
    alt = test_df[test_df["ucak_id"] == int(ucak_id)].sort_values("ucus_sayisi")
    if alt.empty:
        return None

    ist = mp["saglikli_istatistik"]
    ucuslar = [int(x) for x in alt["ucus_sayisi"].tolist()]
    seriler = {}
    for sk in TREND_SENSORLERI:
        if sk in alt.columns and sk in ist:
            vals = [round(float(x), 3) for x in alt[sk].tolist()]
            ort = float(ist[sk]["mean"])
            std = float(ist[sk]["std"]) or 1.0
            ilk_z = round((vals[0] - ort) / std, 2)
            son_z = round((vals[-1] - ort) / std, 2)
            seriler[sk] = {
                "ad": GORUNUR_ISIMLER.get(sk, sk),
                "degerler": vals,
                "ort": round(ort, 3),
                "std": round(std, 4),
                "ilk_deger": vals[0],
                "son_deger": vals[-1],
                "ilk_z": ilk_z,
                "son_z": son_z,
            }

    return {
        "ucak_id": int(ucak_id),
        "toplam_ucus": len(ucuslar),
        "ucuslar": ucuslar,
        "seriler": seriler,
    }


def _kds_baglami_olustur(soru, secili_ucak_id=None, aktif_sekme="ozet"):
    """Groq LLM'e yalnızca gerçek NASA FD003 KDS sayılarını içeren kompakt ve kesin bağlam hazırlar."""
    with DURUM_KILIDI:
        bs = DURUM["bootstrap"]
        umap = DURUM["ucak_haritasi"]
        liderler = DURUM["profil_liderleri"]

    filo = bs["filo"]
    m = bs["model"]["metrikler"]
    hpc = sum(1 for u in filo if u["ariza_tipi"] == "hpc")
    fan = sum(1 for u in filo if u["ariza_tipi"] == "fan")
    sag = sum(1 for u in filo if u["ariza_tipi"] == "saglikli")
    acil = sorted([u for u in filo if u["tahmini_kalan_omur"] < 25 or u["saglik_skoru"] < 30], key=lambda x: x["tahmini_kalan_omur"])

    # Seçili uçağı her zaman 1. sıraya koy; sorudan yalnızca açıkça '#N' veya 'uçak N' geçenleri yakala
    bahsedilen = []
    if secili_ucak_id and int(secili_ucak_id) in umap:
        bahsedilen.append(int(secili_ucak_id))
    for match in re.findall(r"(?:#|uçak\s*#?|ucak\s*#?)(\d{1,3})\b", soru, flags=re.IGNORECASE):
        n = int(match)
        if 1 <= n <= 100 and n in umap and n not in bahsedilen:
            bahsedilen.append(n)

    satirlar = [
        "=== TURBOFANDSS CANLI VERİ BAĞLAMI (NASA C-MAPSS FD003 — 100 TEST UÇAĞI) ===",
        f"Aktif ML Modeli: {m.get('kisa_ad', 'Gradient Boosting')} | MAE: {m.get('mae')} uçuş | RMSE: {m.get('rmse')} | R²: {m.get('r2')} | 16 aktif sensör",
        f"FD003 SADECE 2 GERÇEK ARIZA MODUNA SAHİPTİR: Ana Hava Sıkıştırıcı (HPC) = {hpc} uçak, Ön Pervane (Fan) = {fan} uçak, Sağlıklı = {sag} uçak.",
        f"Acil Bakım / Uçamaz Durumundaki Uçaklar ({len(acil)} adet): " + ", ".join(
            f"#{u['ucak_id']}({u['ariza_etiketi']}, ömür:{u['tahmini_kalan_omur']}, sağlık:%{u['saglik_skoru']})"
            for u in acil[:10]
        ),
        "AHP–TOPSIS Görev Liderleri:",
    ]
    for p_kod, p_ad in [("dengeli", "Dengeli"), ("kritik_gorev", "Kritik Muharebe"), ("uzun_menzil", "Uzun Menzil")]:
        pl = liderler.get(p_kod, {})
        ilk3 = ", ".join(f"#{x['ucak_id']}(TOPSIS:{x['topsis']}, sağlık:%{x['saglik']}, yakıt:{x['yakit']})" for x in pl.get("ilk5", [])[:3])
        satirlar.append(f"  - {p_ad} (CR={pl.get('cr')}): {ilk3}")

    if bahsedilen:
        satirlar.append("İlgili Uçakların Detaylı Sensör & Teşhis Dökümü:")
        for uid in bahsedilen[:5]:
            u = umap[uid]
            kok = u["teshis"]["kok_nedenler"][0]
            saglikli_mi = u["ariza_tipi"] == "saglikli"
            if saglikli_mi:
                en_ust = u["teshis"]["anomaliler"][0]
                sensor_ozet = (
                    f"Tüm sensörler NORMAL çalışma aralığında "
                    f"(en yüksek normal salınım: {en_ust['gorunur_ad']}={en_ust['deger']}, {en_ust['z_skoru']:+.2f}σ NORMAL — arıza yok)"
                )
                durum_metni = "Durum: SAĞLIKLI / NORMAL (HPC ve Ön Pervane tarafında arıza YOK)"
            else:
                anormaller = [a for a in u["teshis"]["anomaliler"] if a["durum"] != "NORMAL"][:3]
                if not anormaller:
                    anormaller = u["teshis"]["anomaliler"][:2]
                sensor_ozet = "Temel Arıza Sensör Kanıtları: " + ", ".join(
                    f"{a['gorunur_ad']}={a['deger']} (ort:{a['normal_ortalama']}, {a['z_skoru']:+.2f}σ {a['durum']})"
                    for a in anormaller
                )
                durum_metni = f"Kök Arıza Modu: {u['ariza_etiketi']} (%{kok['guven_yuzdesi']} güven)"
                yanlar = u["teshis"].get("yan_belirtiler") or []
                if yanlar:
                    yan_str = ", ".join(y.get("bolge", "") for y in yanlar if y.get("bolge"))
                    durum_metni += f" | İkincil Yan Belirtiler (Ayrı Arıza Değil, Z-skoru sapması): {yan_str}"

            satirlar.append(
                f"  * Uçak #{uid}: {u['ucus_sayisi']} uçuş | Tahmini Ömür: {u['tahmini_kalan_omur']} (Gerçek: {u['kalan_ucus_omru']}) | "
                f"Sağlık: %{u['saglik_skoru']} | Yakıt Skoru: {u['yakit_verimlilik_skoru']} | "
                f"Aciliyet: {u['bakim_aciliyeti']} (Puan: {u['bakim_oncelik_puani']}/100) | "
                f"{durum_metni} | {sensor_ozet}"
            )

    satirlar.append(f"Kullanıcının şu an baktığı ekran: {aktif_sekme}")
    return "\n".join(satirlar)


def _yerel_yedek_yanit(soru, secili_ucak_id):
    """Groq API anahtarı yoksa veya internet bağlantısı kesikse gerçek verilerden yerel yanıt üretir."""
    with DURUM_KILIDI:
        umap = DURUM["ucak_haritasi"]
        liderler = DURUM["profil_liderleri"]
        filo = DURUM["bootstrap"]["filo"]

    s_low = soru.lower()
    bulunan = []
    for m in re.findall(r"(?:#|uçak\s*#?|ucak\s*#?)(\d{1,3})\b", soru, flags=re.IGNORECASE):
        n = int(m)
        if 1 <= n <= 100 and n in umap and n not in bulunan:
            bulunan.append(n)

    if len(bulunan) >= 2:
        u1, u2 = umap[bulunan[0]], umap[bulunan[1]]
        return (
            f"**Uçak #{u1['ucak_id']} vs. Uçak #{u2['ucak_id']} Karşılaştırması (Canlı Veri):**\n"
            f"- **Uçak #{u1['ucak_id']}:** {u1['ariza_etiketi']} · Sağlık **%{u1['saglik_skoru']}** · Tahmini Ömür **{u1['tahmini_kalan_omur']} uçuş** · {u1['bakim_aciliyeti']}\n"
            f"- **Uçak #{u2['ucak_id']}:** {u2['ariza_etiketi']} · Sağlık **%{u2['saglik_skoru']}** · Tahmini Ömür **{u2['tahmini_kalan_omur']} uçuş** · {u2['bakim_aciliyeti']}\n"
            f"- **Öncelik:** Daha düşük ömre sahip olan **Uçak #{u1['ucak_id'] if u1['tahmini_kalan_omur'] <= u2['tahmini_kalan_omur'] else u2['ucak_id']}** önce bakıma alınmalıdır."
        )

    if any(k in s_low for k in ("uzun menzil", "menzil", "37", "74", "lider", "en uygun", "komutan")):
        d1 = liderler["dengeli"]["ilk5"][0]
        u1 = liderler["uzun_menzil"]["ilk5"][0]
        return (
            f"**AHP–TOPSIS Görev Liderleri Özeti:**\n"
            f"- **Dengeli Görev 1. Sıra:** Uçak **#{d1['ucak_id']}** (TOPSIS `{d1['topsis']}`, Sağlık `%{d1['saglik']}`)\n"
            f"- **Uzun Menzil 1. Sıra:** Uçak **#{u1['ucak_id']}** (TOPSIS `{u1['topsis']}`, Yakıt Skoru `{u1['yakit']}`)\n"
            f"- Uzun menzil seçildiğinde Yakıt Verimliliği ağırlığı %54'e yükseldiği için yakıt dengesi 100/100 olan **Uçak #{u1['ucak_id']}** öne geçer."
        )

    if any(k in s_low for k in ("brifing", "acil", "bakım", "vardiya", "kritik", "özet")):
        acil = sorted([u for u in filo if u["tahmini_kalan_omur"] < 25 or u["saglik_skoru"] < 30], key=lambda x: x["tahmini_kalan_omur"])
        ilk5 = "\n".join(f"- **Uçak #{u['ucak_id']}:** {u['ariza_etiketi']} · Tahmini ömür **{u['tahmini_kalan_omur']} uçuş** · Sağlık **%{u['saglik_skoru']}**" for u in acil[:5])
        return f"**Acil Bakım Vardiya Brifingi ({len(acil)} Uçak Uçuşa Kapalı):**\n{ilk5}"

    hedef_id = bulunan[0] if bulunan else (int(secili_ucak_id) if secili_ucak_id in umap else 50)
    u = umap[hedef_id]
    if u["ariza_tipi"] == "saglikli":
        return (
            f"- **Durum (Sağlıklı):** **Uçak #{u['ucak_id']}** sağlık **%{u['saglik_skoru']}** ve tahmini **{u['tahmini_kalan_omur']} uçuş** ömrüyle göreve tam hazırdır.\n"
            f"- **Kapsam Kontrolü:** Sistemin izlediği 2 arıza modu olan **Ana Hava Sıkıştırıcı (HPC)** ve **Ön Pervane (Fan)** tarafında hiçbir anomali yoktur.\n"
            f"- **Aksiyon:** Ekstra bakım gerekmez; standart uçuş öncesi rutin kontrol yeterlidir."
        )
    top2 = ", ".join(f"{a['gorunur_ad']} ({a['z_skoru']:+.2f}σ)" for a in u["teshis"]["anomaliler"][:2])
    return (
        f"- **Teşhis:** **Uçak #{u['ucak_id']}** için **{u['ariza_etiketi']}** tespit edildi — **{u['bakim_aciliyeti']}** (Sağlık **%{u['saglik_skoru']}**, Tahmini Ömür **{u['tahmini_kalan_omur']} uçuş**).\n"
        f"- **Temel Kanıt:** {top2}.\n"
        f"- **Aksiyon:** Yalnızca tespit edilen **{u['ariza_etiketi']}** odağında hangar kontrolü uygulanmalıdır."
    )


def _groq_sor(soru, gecmis, secili_ucak_id, aktif_sekme):
    basla = time.perf_counter()
    with DURUM_KILIDI:
        api_key = DURUM["groq_api_key"]
        aktif_model = DURUM["groq_model"]

    if not api_key:
        yanit = _yerel_yedek_yanit(soru, secili_ucak_id)
        return {"yanit": yanit, "kaynak": "yerel", "model": "Yerel Veri Motoru", "sure_sn": round(time.perf_counter() - basla, 2)}

    baglam = _kds_baglami_olustur(soru, secili_ucak_id, aktif_sekme)
    sistem_mesaji = (
        "Sen TurbofanDSS (Savaş Uçağı Motoru Karar Destek Sistemi) içinde çalışan uzman havacılık bakım ve filo karar asistanısın.\n"
        "KESİN KURALLAR:\n"
        "1. PROJE KAPSAMI (2 KÖK ARIZA + İKİNCİL YAN BELİRTİ AYRIMI): NASA FD003 veri setinde YALNIZCA 2 kök arıza tipi vardır: **Ana Hava Sıkıştırıcı (HPC)** ve **Ön Pervane (Fan)**. Bunlar dışındaki uçaklar **Sağlıklı**dır. Arızalı uçakta bağlamda 'İkincil Yan Belirtiler' (örn. Türbin Isı & Soğutma Dengesi s4, s20, s21) varsa bunları ayrı bir 3. kök arıza gibi değil, kök arızaya bağlı ikincil Z-skoru sapması (yan etki) olarak kısaca belirtebilirsin; bağlamda olmayan hiçbir arıza veya alt-sistem uydurma.\n"
        "2. SAĞLIKLI MOTORDA KUSUR ARAMA YASAĞI: Bir uçak SAĞLIKLI / NORMAL durumdaysa (tüm sensörler NORMAL aralığındaysa, örn. sağlık yüksek ve HPC/Ön Pervane arızası yoksa) KESİNLİKLE kusur bulmaya çalışma; aşınma, kirlenme, tıkanıklık veya sensör kalibrasyonu gibi sorunlar uydurma ve ekstra bakım/söküm önerme. Motorun hem HPC hem Ön Pervane açısından temiz ve göreve tam hazır olduğunu, rutin uçuş öncesi kontrolün yeterli olduğunu kısa ve güven veren bir dille yaz.\n"
        "3. ARIZALI MOTORDA SADELİK: Gerçek bir HPC veya Ön Pervane arızasında gereksiz uzun teknik detaylara girme. Yalnızca (a) tespit edilen tek kök arıza ve aciliyet, (b) bu arızayı kanıtlayan temel 1-2 sensör (ve varsa ikincil yan belirtinin ayrı arıza olmayıp yan etki olduğu), (c) bakım ekibinin yapacağı tek net öncelikli aksiyonu yaz.\n"
        "4. BİÇİM: Türkçe, sade, net ve kurumsal ol. ASLA Markdown tablosu (|...|) veya HTML etiketi (<br>) kullanma. Yalnızca 3 kısa madde (- ...) ve **kalın** vurgularla en fazla 100 kelimede özetle. Verilmeyen hiçbir sayıyı veya birimi (kPa vb.) uydurma; sensör değerlerini bağlamdaki ham sayı ve Z-skoruyla yaz.\n\n"
        + baglam
    )

    mesajlar = [{"role": "system", "content": sistem_mesaji}]
    for m in (gecmis or [])[-6:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            mesajlar.append({"role": m["role"], "content": str(m["content"])[:900]})
    mesajlar.append({"role": "user", "content": soru})

    istek_sozluk = {
        "model": aktif_model,
        "messages": mesajlar,
        "temperature": 0.25,
        "max_tokens": 700,
    }
    if "gpt-oss" in aktif_model:
        istek_sozluk["reasoning_effort"] = "low"

    govde = json.dumps(istek_sozluk).encode("utf-8")

    req = urllib.request.Request(
        GROQ_URL,
        data=govde,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "TurbofanDSS/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            metin = (data["choices"][0]["message"].get("content") or "").strip()
            metin = re.sub(r"<think>[\s\S]*?</think>\s*", "", metin).strip()
            if not metin:
                metin = _yerel_yedek_yanit(soru, secili_ucak_id)
            return {
                "yanit": metin,
                "kaynak": "groq",
                "model": aktif_model,
                "sure_sn": round(time.perf_counter() - basla, 2),
            }
    except urllib.error.HTTPError as e:
        hata_govde = e.read().decode("utf-8", errors="ignore")[:220]
        if e.code == 401:
            return {
                "yanit": "Groq API anahtarı geçersiz görünüyor (HTTP 401). Yerel KDS yanıtı:\n\n" + _yerel_yedek_yanit(soru, secili_ucak_id),
                "kaynak": "hata_yedek",
                "model": "Yerel Yedek",
                "sure_sn": round(time.perf_counter() - basla, 2),
            }
        return {
            "yanit": f"Groq servisi geçici hata döndürdü (HTTP {e.code}). Yerel motor yanıtı:\n\n" + _yerel_yedek_yanit(soru, secili_ucak_id),
            "kaynak": "hata_yedek",
            "model": f"Yerel Yedek ({hata_govde[:40]})",
            "sure_sn": round(time.perf_counter() - basla, 2),
        }
    except Exception:
        return {
            "yanit": "İnternet/Groq bağlantısı kurulamadığı için yerel KDS motoruyla yanıtlandı:\n\n" + _yerel_yedek_yanit(soru, secili_ucak_id),
            "kaynak": "hata_yedek",
            "model": "Yerel Yedek",
            "sure_sn": round(time.perf_counter() - basla, 2),
        }


def verileri_baslat():
    DURUM["groq_api_key"] = _env_anahtar_yukle()
    DURUM["groq_model"] = _groq_aktif_model_bul(DURUM["groq_api_key"])
    print("[TurbofanDSS] NASA FD003 verileri ve yapay zeka modeli yükleniyor...", flush=True)
    paket, train_df, test_df = modeli_egit_veya_yukle("FD003", yeniden_egit=False)
    DURUM["train_df"] = train_df
    DURUM["test_df"] = test_df
    DURUM["filo_ham"] = filo_son_durumu_getir(test_df)
    _durumu_hazirla(paket)
    groq_bilgi = DURUM["groq_model"] if DURUM["groq_api_key"] else "Yerel Mod (GROQ_API_KEY yok)"
    print(f"[TurbofanDSS] Hazır! Model: {paket['algoritma']} | AI: {groq_bilgi}", flush=True)


class ApiHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json_gonder(self, veri, durum=200):
        govde = json.dumps(veri, ensure_ascii=False).encode("utf-8")
        self.send_response(durum)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(govde)))
        self.end_headers()
        self.wfile.write(govde)

    def _govde_oku(self):
        uzunluk = int(self.headers.get("Content-Length", "0"))
        if uzunluk <= 0:
            return {}
        return json.loads(self.rfile.read(uzunluk).decode("utf-8"))

    def do_GET(self):
        yol = self.path.split("?")[0]
        sorgu = self.path.split("?", 1)[1] if "?" in self.path else ""

        if yol in ("/", "/index.html"):
            with open(HTML_YOLU, "rb") as f:
                icerik = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(icerik)))
            self.end_headers()
            self.wfile.write(icerik)
            return

        if yol.startswith("/vendor/"):
            dosya_adi = os.path.basename(yol)
            dosya_yolu = os.path.join(VENDOR_KLASORU, dosya_adi)
            if dosya_adi and os.path.isfile(dosya_yolu):
                with open(dosya_yolu, "rb") as f:
                    icerik = f.read()
                mime = "application/javascript; charset=utf-8" if dosya_adi.endswith(".js") else "text/css; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(icerik)))
                self.end_headers()
                self.wfile.write(icerik)
                return
            self.send_error(404, "Vendor file not found")
            return

        if yol == "/api/bootstrap":
            with DURUM_KILIDI:
                DURUM["bootstrap"]["groq_aktif"] = bool(DURUM["groq_api_key"])
                self._json_gonder(DURUM["bootstrap"])
            return

        if yol == "/api/ucak/gecmis":
            m = re.search(r"ucak_id=(\d+)", sorgu)
            uid = int(m.group(1)) if m else 50
            gecmis = _ucak_gecmisi_getir(uid)
            if not gecmis:
                self._json_gonder({"hata": "Uçak geçmişi bulunamadı"}, 404)
                return
            self._json_gonder(gecmis)
            return

        self.send_error(404, "Not Found")

    def do_POST(self):
        yol = self.path.split("?")[0]
        try:
            veri = self._govde_oku()

            if yol == "/api/asistan/anahtar":
                with DURUM_KILIDI:
                    _env_anahtar_kaydet(veri.get("api_key", ""))
                    aktif = bool(DURUM["groq_api_key"])
                    DURUM["groq_model"] = _groq_aktif_model_bul(DURUM["groq_api_key"])
                    if DURUM["bootstrap"]:
                        DURUM["bootstrap"]["groq_aktif"] = aktif
                        DURUM["bootstrap"]["groq_model"] = DURUM["groq_model"]
                    mod_ad = DURUM["groq_model"]
                self._json_gonder({"groq_aktif": aktif, "model": mod_ad})
                return

            if yol == "/api/asistan/sor":
                soru = str(veri.get("soru", "")).strip()
                if not soru:
                    self._json_gonder({"hata": "Boş soru"}, 400)
                    return
                yanit = _groq_sor(
                    soru=soru,
                    gecmis=veri.get("gecmis", []),
                    secili_ucak_id=veri.get("secili_ucak_id"),
                    aktif_sekme=veri.get("aktif_sekme", "ozet"),
                )
                self._json_gonder(yanit)
                return

            if yol == "/api/bakim/teshis":
                uid = int(veri.get("ucak_id", 50))
                sensorler = veri.get("sensorler", {})
                ucus = int(veri.get("ucus_sayisi", 0))
                with DURUM_KILIDI:
                    mp = DURUM["model_paketi"]
                skor = tek_ucak_skorla(sensorler, mp)
                rapor = ariza_teshisi_yap(
                    ucak_id=uid,
                    sensor_sozlugu=sensorler,
                    tahmini_kalan_omur=skor["tahmini_kalan_omur"],
                    saglik_skoru=skor["saglik_skoru"],
                    saglikli_istatistik=mp["saglikli_istatistik"],
                    ucus_sayisi=ucus,
                )
                self._json_gonder({"skor": skor, "teshis": rapor})
                return

            if yol == "/api/pilot/simulasyon":
                uid = int(veri.get("ucak_id", 37))
                with DURUM_KILIDI:
                    mp = DURUM["model_paketi"]
                    filo_kayit = DURUM["ucak_haritasi"].get(uid)
                if not filo_kayit:
                    self._json_gonder({"hata": "Uçak bulunamadı"}, 404)
                    return

                ozel = veri.get("ozel_sensor_degisimleri") or None
                sonuc = pilot_simulasyonu_calistir(
                    ucak_id=uid,
                    mevcut_sensorler=filo_kayit["sensorler"],
                    model_paketi=mp,
                    mevcut_yakit_kg=float(veri.get("mevcut_yakit_kg", 3000)),
                    hedef_menzil_km=float(veri.get("hedef_menzil_km", 800)),
                    en_yakin_us_km=float(veri.get("en_yakin_us_km", 220)),
                    ucus_modu=str(veri.get("ucus_modu", "standart")),
                    senaryo_adi=str(veri.get("senaryo_adi", "normal")),
                    ozel_sensor_degisimleri=ozel,
                    ucus_sayisi=filo_kayit["ucus_sayisi"],
                )
                self._json_gonder(sonuc)
                return

            if yol == "/api/model/egit":
                mod = veri.get("mod", "tekli")
                kod = veri.get("algoritma_kodu", "gradient_boosting")
                with DURUM_KILIDI:
                    hazir = (DURUM["train_df"], DURUM["test_df"])
                    mevcut_tablo = list(DURUM["bootstrap"]["model"]["karsilastirma_tablosu"])

                if mod == "dortlu":
                    en_iyi, _, _ = dort_modeli_egit_ve_karsilastir(senaryo="FD003", en_iyiyi_kaydet=True)
                    yeni_paket = en_iyi
                else:
                    ayar = {
                        "linear_regression": (1, 1),
                        "decision_tree": (1, 10),
                        "random_forest": (150, 12),
                        "gradient_boosting": (200, 6),
                    }.get(kod, (150, 12))
                    yeni_paket = tek_model_egit(
                        senaryo="FD003",
                        algoritma_kodu=kod,
                        agac_sayisi=ayar[0],
                        derinlik=ayar[1],
                        kaydet=False,
                        hazir_veriler=hazir,
                    )
                    guncel = False
                    for i, row in enumerate(mevcut_tablo):
                        if row.get("algoritma_kodu") == kod:
                            mevcut_tablo[i] = dict(yeni_paket["metrikler"])
                            guncel = True
                    if not guncel:
                        mevcut_tablo.append(dict(yeni_paket["metrikler"]))
                    yeni_paket["karsilastirma_tablosu"] = mevcut_tablo
                    os.makedirs(MODEL_KLASORU, exist_ok=True)
                    joblib.dump(yeni_paket, os.path.join(MODEL_KLASORU, "FD003_omur_modeli.joblib"))

                with DURUM_KILIDI:
                    _durumu_hazirla(yeni_paket)
                    yanit = DURUM["bootstrap"]
                self._json_gonder(yanit)
                return

            self.send_error(404, "Endpoint not found")
        except Exception as exc:
            self._json_gonder({"hata": str(exc)}, 500)


def sunucuyu_baslat(port=8787, tarayici_ac=True):
    verileri_baslat()
    sunucu = ThreadingHTTPServer(("127.0.0.1", int(port)), ApiHandler)
    adres = f"http://127.0.0.1:{port}"
    print(f"[TurbofanDSS] Web arayüzü çalışıyor: {adres}", flush=True)
    print("[TurbofanDSS] Kapatmak için Ctrl+C tuşlarına basabilirsiniz.", flush=True)
    if tarayici_ac:
        threading.Timer(0.7, lambda: webbrowser.open(adres)).start()
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        print("\n[TurbofanDSS] Sunucu kapatıldı.")
    finally:
        sunucu.server_close()
