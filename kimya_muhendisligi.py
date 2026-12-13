import asyncio, hashlib, io, json, re, time, wave
from datetime import datetime
from math import gcd
from pathlib import Path
import edge_tts, numpy as np, qrcode, streamlit as st, whisper
from scipy.signal import resample_poly

st.set_page_config(page_title="Kimya Mühendisliği AI Sözlü Mülakat", page_icon="⚗️", layout="wide")
BASE = Path(__file__).parent
OUT = BASE / "kayitlar"
OUT.mkdir(exist_ok=True)

@st.cache_resource
def yukle_whisper():
    return whisper.load_model("small")

async def tts_uret(metin):
    buf = io.BytesIO()
    comm = edge_tts.Communicate(metin, "tr-TR-EmelNeural", rate="+0%")
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()

def sahne_gorseli(ikon, baslik, alt_not, r1, r2):
    html = f'<div style="background:linear-gradient(135deg,{r1},{r2});padding:20px;border-radius:14px;color:white;margin-bottom:10px;display:flex;align-items:center;gap:16px;"><div style="font-size:48px;background:rgba(255,255,255,0.2);padding:12px;border-radius:12px;">{ikon}</div><div><div style="font-size:19px;font-weight:700;">{baslik}</div><div style="font-size:13px;opacity:0.9;">{alt_not}</div></div></div>'
    st.markdown(html, unsafe_allow_html=True)

def qr_olustur(url):
    img = qrcode.make(url)
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()

SORULAR_SAHA = [
    {"id": "S1", "tur": "1. Akademik Bilgiyi Sahaya Aktarma",
     "soru": "Kimya mühendisliğinde aldığınız hangi dersin bu işte en çok işinize yarayacağını düşünüyorsunuz? Bir örnekle anlatın.",
     "kriter": ["kütle", "enerji", "termodinamik", "akışkan", "ısı", "reaksiyon", "proses", "örnek", "denge", "hesap"], "yasak": ["hiçbiri", "işe yaramaz"]},
    {"id": "S2", "tur": "2. Yeni Ekipman Öğrenme Disiplini",
     "soru": "Daha önce hiç görmediğiniz bir ekipmandan sorumlu olsanız, ilk haftanızda onu nasıl öğrenirsiniz?",
     "kriter": ["kılavuz", "p&id", "akış", "operatör", "sorarım", "güvenlik", "saha", "incele", "bakım", "prosedür"], "yasak": ["kurcalarım", "deneme yanılma"]},
    {"id": "S3", "tur": "3. Hata Analizi ve Öz-Farkındalık",
     "soru": "Bir hata yaptığınız veya yanlış bir varsayımda bulunduğunuz bir durumu anlatın. Nasıl fark ettiniz ve sonrasında neyi değiştirdiniz?",
     "kriter": ["hata", "varsayım", "kontrol", "fark", "analiz", "düzelttim", "tekrar", "ders", "veri", "doğrula"], "yasak": ["hiç hata yapmam"]},
    {"id": "S4", "tur": "4. Saha Operatörü ile İşbirliği",
     "soru": "Deneyimli bir operatör, hazırladığınız iyileştirme önerisinin sahada işe yaramayacağını söylüyor. Ne yaparsınız?",
     "kriter": ["dinle", "neden", "saha", "tecrübe", "birlikte", "incele", "ortak", "revize", "saygı", "geri bildirim"], "yasak": ["ben mühendisim", "dinlemem"]},
    {"id": "S5", "tur": "5. Anomali Farkındalığı ve İnisiyatif",
     "soru": "Üretim sürerken bir göstergenin normalden farklı bir değer gösterdiğini fark ettiniz, ama henüz alarm yok ve herkes meşgul. Ne yaparsınız?",
     "kriter": ["kontrol", "trend", "geçmiş", "saha", "doğrula", "operatör", "haber", "bildir", "güvenlik", "beklemem"], "yasak": ["alarm çalana kadar beklerim", "karışmam"]}
]

SORULAR_TEKNIK = [
    {"id": "T1", "tur": "1. Enstrüman Havası Kesintisi & Fail-Safe (FC)",
     "soru": "Enstrüman havası kesildi. P&ID'de soğutma suyu vanasında FC (Fail-Close) yazdığını görüyorsunuz. Ne olur, nasıl düşünürsünüz?",
     "kriter": ["kapanır", "soğutma", "kesilir", "ısınır", "sıcaklık", "güvenlik", "prosedür", "haber", "bildir", "risk"], "yasak": ["açılır", "sorun olmaz"]},
    {"id": "T2", "tur": "2. Basınçlı Kap ve PSV İzolasyon Vanası",
     "soru": "Sahada, basınçlı bir kabın PSV (Emniyet Vanası) giriş vanasını kapalı buldunuz. P&ID'de kilitli açık (LO/CSO) olması gerekiyor. Ne yaparsınız?",
     "kriter": ["korumasız", "basınç", "kontrol odası", "haber", "bildir", "yetki", "prosedür", "aç", "kayıt", "kilit"], "yasak": ["hemen kendim açarım", "bırakırım"]},
    {"id": "T3", "tur": "3. Seviye Transmitteri Çelişkisi ve Taşma Riski",
     "soru": "Ekranda tank seviyesi düşük görünüyor, ancak operatör tankın dolmak üzere olduğunu söylüyor. P&ID elinizde. İlk ne yaparsınız?",
     "kriter": ["besleme", "kes", "azalt", "taşma", "önle", "transmitter", "döngü", "vana", "incele", "prosedür"], "yasak": ["ekrana güvenirim", "pompayı hızlandırırım"]}
]
def kucult(s):
    return s.replace("I", "ı").replace("İ", "i").lower()

def ses_coz(audio_bytes):
    if not audio_bytes or len(audio_bytes) < 2000:
        return ""
    try:
        model = yukle_whisper()
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sr, ch, raw = wf.getframerate(), wf.getnchannels(), wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            audio = audio.reshape(-1, ch).mean(axis=1)
        if sr != 16000:
            g = gcd(16000, sr)
            audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
        if len(audio) < 3000:
            return ""
        tepe = float(np.max(np.abs(audio)))
        if tepe > 0.0005:
            audio = (audio / tepe) * 0.9
        res = model.transcribe(audio, language="tr", fp16=False, beam_size=2, temperature=0.0, initial_prompt="Merhaba, kimya mühendisliği öğrencisiyim. Termodinamik, akışkanlar mekaniği, ısı transferi, P&ID, enstrüman havası, fail close, PSV emniyet vanası, transmitter, proses güvenliği.")
        return res.get("text", "").strip()
    except Exception:
        return ""

def puanla_bolum(liste, cevap_map):
    sp = {}
    zayif = []
    for q in liste:
        t = kucult(cevap_map.get(q["id"], ""))
        kelime = len(t.split())
        if kelime == 0:
            sp[q["id"]] = 0
            zayif.append(q["tur"].split(". ", 1)[-1])
            continue
        if any(kucult(y) in t for y in q["yasak"]):
            sp[q["id"]] = 20
            zayif.append(q["tur"].split(". ", 1)[-1])
            continue
        eslesen = sum(1 for w in q["kriter"] if kucult(w) in t)
        p = min(100, 50 + min(35, eslesen * 9) + min(15, round((kelime / 12) * 15)))
        sp[q["id"]] = p
        if p < 65:
            zayif.append(q["tur"].split(". ", 1)[-1])
    ort = round(sum(sp.values()) / len(liste), 1)
    return ort, zayif

st.sidebar.title("📱 Kimya Mühendisliği Katılım (QR)")
url = st.sidebar.text_input("Genel Yayın Linki:", value="https://streamlit.app")
st.sidebar.image(qr_olustur(url), caption="Telefon Kamerasını Tutun", width=260)
st.sidebar.markdown(f"**Aktif Link:** [{url}]({url})")

s1, s2, s3 = st.tabs(["⚗️ 1. Sözlü & Teknik Mülakat (8 Soru)", "🛡️ 2. Proses Güvenliği & P&ID Arenası (7 Soru)", "🏆 3. Yönetici Değerlendirme Paneli"])

with s1:
    st.subheader("⚗️ Kimya Mühendisliği — Saha ve Teknik Vaka Mülakatı (8 Soru)")
    st.caption("1., 2. ve 3. sınıf öğrencilerimiz için hazırlanmıştır. Önce 5 saha/davranışsal soruyu, ardından 3 teknik P&ID vaka sorusunu yanıtlayınız.")
    ad = st.text_input("Adınız, Soyadınız ve Sınıfınız (Örn: Berkay Yılmaz - 2. Sınıf):", key="km_ad")
    if ad:
        st.markdown("### Bölüm A: Saha Yaklaşımı ve Mühendislik Düşüncesi (5 Soru)")
        for i, q in enumerate(SORULAR_SAHA, 1):
            st.markdown(f"#### {q['tur']}")
            sahne_gorseli("🏭", q["tur"], "Saha Mühendisliği & Operasyonel İletişim", "#1e3a8a", "#2563eb")
            st.info(q["soru"])
            if st.button(f"🔊 Soruyu Sesli Dinle ({i})", key=f"tts_{q['id']}"):
                st.audio(asyncio.run(tts_uret(q["soru"])), format="audio/mp3", autoplay=True)
            ses = st.audio_input(f"🎤 Sesli Yanıt Kaydet ({i})", key=f"mic_{q['id']}")
            if ses:
                veri = ses.getvalue()
                h = hashlib.md5(veri).hexdigest()
                if st.session_state.get(f"hash_{q['id']}") != h:
                    with st.spinner("Türkçe konuşmanız metne dönüştürülüyor..."):
                        st.session_state[f"ta_{q['id']}"] = ses_coz(veri)
                        st.session_state[f"hash_{q['id']}"] = h
            st.text_area("Yanıtınız:", key=f"ta_{q['id']}", height=80)

        st.markdown("---")
        st.markdown("### Bölüm B: Teknik Beceri & P&ID Proses Güvenliği Vakaları (3 Soru)")
        for i, q in enumerate(SORULAR_TEKNIK, 6):
            st.markdown(f"#### {q['tur']}")
            sahne_gorseli("⚠️", q["tur"], "Kritik Proses Güvenliği & Enstrümantasyon Vakası", "#9a3412", "#ea580c")
            st.warning(q["soru"])
            if st.button(f"🔊 Teknik Vakayı Dinle ({i})", key=f"tts_{q['id']}"):
                st.audio(asyncio.run(tts_uret(q["soru"])), format="audio/mp3", autoplay=True)
            ses = st.audio_input(f"🎤 Teknik Çözümünüzü Anlatın ({i})", key=f"mic_{q['id']}")
            if ses:
                veri = ses.getvalue()
                h = hashlib.md5(veri).hexdigest()
                if st.session_state.get(f"hash_{q['id']}") != h:
                    with st.spinner("Çözümünüz metne dönüştürülüyor..."):
                        st.session_state[f"ta_{q['id']}"] = ses_coz(veri)
                        st.session_state[f"hash_{q['id']}"] = h
            st.text_area("Teknik Çözümünüz:", key=f"ta_{q['id']}", height=85)

        if st.button("✅ 8 Soruluk Kimya Mühendisliği Mülakatını Tamamla", type="primary"):
            c_saha = {q["id"]: str(st.session_state.get(f"ta_{q['id']}", "")).strip() for q in SORULAR_SAHA}
            c_tek = {q["id"]: str(st.session_state.get(f"ta_{q['id']}", "")).strip() for q in SORULAR_TEKNIK}
            p_saha, z_saha = puanla_bolum(SORULAR_SAHA, c_saha)
            p_tek, z_tek = puanla_bolum(SORULAR_TEKNIK, c_tek)
            mul_ort = round((p_saha * 0.50) + (p_tek * 0.50), 1)
            tum_zayif = z_saha + z_tek
            g_metin = "Geliştirilebilir Yanlar: " + ", ".join(tum_zayif) if tum_zayif else "Tüm saha iletişimi ve P&ID proses güvenliği vakalarında güçlü performans"
            kayit = {"Aday": ad, "Mulakat Puan": mul_ort, "Saha (5 Soru)": p_saha, "Teknik P&ID (3 Soru)": p_tek, "Gelisim": g_metin}
            (OUT / f"kimya_mul_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9]+', '_', ad)}.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {ad}! Mülakat Puanınız: {mul_ort}/100 (Saha: {p_saha} | Teknik P&ID: {p_tek})")
with s2:
    st.subheader("🛡️ Proses Güvenliği, P&ID ve Ekipman Arenası (7 Soruluk Yarışma)")
    st.caption("Sahadaki kritik P&ID sembollerini ve proses güvenliği reflekslerini en hızlı çözen canlı podyumda zirveye çıkar!")
    OYUN = [
        {"s": "1. 💨 Fail-Open (FO) Vana Mantığı: P&ID'de bir reaktörün acil tahliye (vent) vanasında FO yazıyor. Enstrüman havası kesilirse ne olur?", "o": ["A) Vana tamamen kapanır", "B) Vana yay kuvvetiyle tamamen açılır ve reaktör basıncını güvenle tahliye eder", "C) Vana olduğu konumda kilitlenir", "D) Pompa durur"], "d": 1},
        {"s": "2. 🔒 Kilitli Açık (LO / CSO) Vana: P&ID'de bir emniyet vanası (PSV) hattında 'LO' (Locked Open) ibaresi ne anlama gelir?", "o": ["A) Vana sadece bakım sırasında açılır", "B) Vana normal işletmede kesinlikle açık tutulmalı ve yetkisiz kapatılmaması için fiziksel olarak kilitlenmelidir", "C) Vana düşük debide çalışır", "D) Vana otomatik kontrollüdür"], "d": 1},
        {"s": "3. 🌡️ Isı Değiştirici (Eşanjör) Başlatma: Soğuk bir eşanjörü devreye alırken termal şoku önlemek için doğru sıra hangisidir?", "o": ["A) Önce çok sıcak akışkanı aniden vermek", "B) Önce soğuk tarafı doldurup akışı başlatmak, ardından sıcak akışkanı kademeli olarak açmak", "C) İkisini aynı anda tam kapasite açmak", "D) Havasını almadan çalıştırmak"], "d": 1},
        {"s": "4. ⚙️ Santrifüj Pompa Kavitasyonu: Sahada santrifüj pompadan 'içinde çakıl taşları dönüyormuş gibi' ses geliyor ve basınç dalgalanıyor. Ne olmuştur?", "o": ["A) Pompa çok verimli çalışıyordur", "B) Emme hattında basınç buhar basıncının altına düşmüş ve kavitasyon başlamıştır; emme vanası ve tank seviyesi kontrol edilmelidir", "C) Motor ters dönüyordur", "D) Akışkan çok soğuktur"], "d": 1},
        {"s": "5. 🧪 Kütle Denkliği Refleksi: Sürekli çalışan bir karıştırma tankına giren debi 100 kg/sa, çıkan debi 85 kg/sa ise sistemde ne oluyordur?", "o": ["A) Sistem yatışkın (steady-state) haldedir", "B) Tank içinde saatte 15 kg birikim (seviye artışı) vardır ve taşma riski oluşur", "C) Reaksiyon hızlanmıştır", "D) Yoğunluk azalmıştır"], "d": 1},
        {"s": "6. 🧯 Kimyasal Sızıntı & MSDS: Sahada bilmediğiniz bir kimyasalın sızdığını gördünüz. İlk bakacağınız teknik doküman hangisidir?", "o": ["A) Satın alma faturası", "B) Güvenlik Bilgi Formu (MSDS / SDS) — Kişisel koruyucu donanım ve müdahale talimatı", "C) Vardiya çizelgesi", "D) Kalite kontrol sertifikası"], "d": 1},
        {"s": "7. 🏆 Final (LOTO / EKED Prosedürü): Bir pompa üzerinde mekanik bakım yapılacaksa enerji kesildikten sonra uygulanması gereken hayat kurtarıcı adım nedir?", "o": ["A) Kontrol odasına sözlü haber vermek yeterlidir", "B) Kilitleme ve Etiketleme (LOTO / EKED) uygulayarak pompanın yanlışlıkla çalıştırılmasını fiziksel olarak engellemek", "C) Sadece vanayı kapatmak", "D) Uyarısız bakıma başlamak"], "d": 1}
    ]
    G_KART = [("💨","Fail-Safe Mantığı","Enstrüman Havası & Vanalar","#1e3a8a","#2563eb"),("🔒","PSV & Kilitli Vana","Basınç Güvenliği Kuralları","#991b1b","#dc2626"),("🌡️","Isı Transferi","Eşanjör Devreye Alma","#92400e","#d97706"),("⚙️","Akışkanlar Mekaniği","Pompa ve Kavitasyon","#065f46","#059669"),("🧪","Kütle Denkliği","Yatışkın Hal ve Birikim","#4c1d95","#7c3aed"),("🧯","Kimyasal Güvenlik","MSDS / SDS Analizi","#0f766e","#14b8a6"),("🏆","LOTO / EKED","Bakım Emniyeti Şampiyonu","#b45309","#f59e0b")]
    y_ad = st.text_input("Adınız, Soyadınız ve Sınıfınız (1. sekmedeki aynı adı yazınız):", key="km_arena_ad")
    if y_ad:
        t0 = st.session_state.setdefault("km_t0", time.time())
        sec = []
        for idx, q in enumerate(OYUN):
            ik, b1, b2, c1, c2 = G_KART[idx % len(G_KART)]
            sahne_gorseli(ik, b1, b2, c1, c2)
            st.markdown(f"**{q['s']}**")
            c = st.radio("İşaretle:", q["o"], key=f"km_{idx}", index=None)
            sec.append(q["o"].index(c) if c else -1)
        if st.button("🚀 Proses Güvenliği Yanıtlarını Gönder ve Podyumu Gör", type="primary"):
            sure = round(time.time() - t0, 1)
            dogru = sum(1 for i, q in enumerate(OYUN) if sec[i] == q["d"])
            ham_puan = round((dogru / 7) * 85, 1)
            hiz_bonusu = min(15.0, round(max(0, (120 - sure) / 120) * 15, 1)) if dogru > 0 else 0.0
            puan_100 = min(100.0, round(ham_puan + hiz_bonusu, 1))
            unvan = "👑 Efsanevi Proses Güvenliği Lideri" if puan_100 >= 85 else ("⚗️ Altın P&ID Mühendisi" if puan_100 >= 70 else ("⚡ Hızlı Saha Analisti" if puan_100 >= 50 else "🌱 Gelişen Proses Mühendisi"))
            oyun_dosya = OUT / f"kimya_oyun_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9]+', '_', y_ad)}.json"
            oyun_dosya.write_text(json.dumps({"Oyuncu": y_ad, "Unvan": unvan, "Puan": puan_100, "İsabet": f"{dogru}/7", "Süre": f"{sure} sn"}, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {y_ad}! Unvanın: {unvan} — Arena Puanın: {puan_100}/100 ({dogru}/7 İsabet, {sure} sn)")
            karne = " - ".join([f"S{i+1}: {'✅' if sec[i]==q['d'] else '❌'}" for i, q in enumerate(OYUN)])
            st.info(f"Anlık Soru Karnen: {karne}")
    podyum_list = []
    for of in sorted(OUT.glob("kimya_oyun_*.json")):
        try:
            d = json.loads(of.read_text(encoding="utf-8"))
            podyum_list.append({"Oyuncu": d.get("Oyuncu", "-"), "Arena Puanı (100)": d.get("Puan", 0), "Unvan": d.get("Unvan", "-"), "İsabet": d.get("İsabet", "-"), "Süre": d.get("Süre", "-")})
        except Exception:
            pass
    if podyum_list:
        st.markdown("### 🏅 Canlı Proses Güvenliği & P&ID Arenası Podyumu")
        sirali = sorted(podyum_list, key=lambda x: -x["Arena Puanı (100)"])
        st.dataframe(sirali, width="stretch", hide_index=True)

with s3:
    st.subheader("🏆 Yönetici & Akademisyen Değerlendirme Paneli (%50 Mülakat + %50 Proses Güvenliği Arenası)")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 Tüm Sonuçları Yenile"):
            st.rerun()
    with c2:
        if st.button("🗑️ Kimya Müh. Deneme Kayıtlarını Sil"):
            for f in OUT.glob("kimya_*.json"):
                f.unlink(missing_ok=True)
            st.rerun()
    mul_map, oyun_map = {}, {}
    for f in sorted(OUT.glob("kimya_mul_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            ak = str(d.get("Aday", "-")).strip()
            mul_map[ak.lower()] = (ak, float(d.get("Mulakat Puan", 0)), float(d.get("Saha (5 Soru)", 0)), float(d.get("Teknik P&ID (3 Soru)", 0)), d.get("Gelisim", "-"))
        except Exception:
            pass
    for of in sorted(OUT.glob("kimya_oyun_*.json")):
        try:
            x = json.loads(of.read_text(encoding="utf-8"))
            oa = str(x.get("Oyuncu", "-")).strip()
            oyun_map[oa.lower()] = (oa, float(x.get("Puan", 0)), x.get("Unvan", "-"))
        except Exception:
            pass
    tum = sorted(set(mul_map.keys()).union(set(oyun_map.keys())))
    if tum:
        birlesik = []
        for k in tum:
            ma, mp, msaha, mtek, mg = mul_map.get(k, ("", 0.0, 0.0, 0.0, "Mülakat bekleniyor"))
            oa, op, ou = oyun_map.get(k, ("", 0.0, "-"))
            nihai = round((mp * 0.50) + (op * 0.50), 1)
            birlesik.append({"Aday": ma if ma else oa, "Nihai Ortalama (100)": nihai, "Mülakat Ort (100)": mp, "Saha (5 Soru)": msaha, "Teknik P&ID (3 Soru)": mtek, "P&ID Arenası (100)": op, "Arena Unvanı": ou, "Geliştirilebilir Yanlar": mg})
        birlesik.sort(key=lambda r: (-r["Nihai Ortalama (100)"], -r["Teknik P&ID (3 Soru)"]))
        for idx, r in enumerate(birlesik, 1):
            r["Sıra"] = idx
        cols = ["Sıra", "Aday", "Nihai Ortalama (100)", "Mülakat Ort (100)", "Saha (5 Soru)", "Teknik P&ID (3 Soru)", "P&ID Arenası (100)", "Arena Unvanı", "Geliştirilebilir Yanlar"]
        birlesik = [{c: r[c] for c in cols} for r in birlesik]
        lider = next(iter(birlesik))
        st.success(f"🥇 1. SIRA (EN YÜKSEK ORTALAMA): **{lider['Aday']}** — Nihai Ortalama: **{lider['Nihai Ortalama (100)']} / 100**")
        st.dataframe(birlesik, width="stretch", hide_index=True)
    else:
        st.info("Henüz Kimya Mühendisliği mülakat veya arena kaydı bulunmuyor.")
