import asyncio, hashlib, io, json, re, socket, time, wave
from datetime import datetime
from math import gcd
from pathlib import Path
import edge_tts, numpy as np, qrcode, streamlit as st, whisper
from scipy.signal import resample_poly

st.set_page_config(page_title="Hemşirelik AI Sözlü Mülakat", page_icon="🩺", layout="wide")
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

SORULAR = [
    {"id": "S1", "tur": "1. Tanışma ve Mesleki Motivasyon",
     "soru": "Kendinizi kısaca tanıtır mısınız? Sizi hemşirelik mesleğini seçmeye iten en temel motivasyon neydi?",
     "kriter": ["merhaba", "adım", "hemşire", "öğrenci", "sınıf", "insan", "yardım", "sağlık", "bakım", "empati"], "yasak": ["mecburiyet", "öylesine"]},
    {"id": "S2", "tur": "2. Hasta Güvenliği ve Dikkat",
     "soru": "Henüz klinik tecrübeniz sınırlıyken, ilaç uygulamaları ve hasta güvenliği konusunda hata yapmamak için nasıl bir çalışma disiplini izlersiniz?",
     "kriter": ["kontrol", "doğru", "ilaç", "doz", "kimlik", "sorarım", "danış", "dikkat", "prosedür", "kayıt"], "yasak": ["ezbere", "sorun olmaz"]},
    {"id": "S3", "tur": "3. Öfkeli Hasta Yakını Yönetimi",
     "soru": "Klinikte veya acil serviste sırasını beklerken öfkelenen ve 'Bizimle hiç ilgilenmiyorsunuz!' diyen bir hasta yakınına nasıl yanıt verirsiniz?",
     "kriter": ["anlıyorum", "sakin", "dinle", "bilgi", "açıkla", "öncelik", "triyaj", "iletişim", "güven", "yardımcı"], "yasak": ["bağırırım", "güvenliği çağırırım", "beklemek zorundasınız"]},
    {"id": "S4", "tur": "4. Tedavi Uyumu ve Empatik İkna",
     "soru": "Tedavisini veya ilacını reddeden kaygılı bir hastayı, onun haklarına saygı duyarak tedaviye nasıl ikna edersiniz? Sosyal hayatınızdan bir ikna örneği verebilir misiniz?",
     "kriter": ["ikna", "neden", "korku", "dinle", "açıkla", "fayda", "örnek", "arkadaş", "aile", "güven"], "yasak": ["zorlarım", "kendi bilir"]},
    {"id": "S5", "tur": "5. Klinik ve Mesleki Gelişim Planı",
     "soru": "Hemşirelik alanında klinik becerilerinizi ve bilimsel bilginizi geliştirmek için neler yapmayı planlıyorsunuz?",
     "kriter": ["staj", "uygulama", "kongre", "eğitim", "makale", "sertifika", "ilk yardım", "gönüllü", "araştırma", "geliş"], "yasak": ["hiçbir şey"]},
    {"id": "S6", "tur": "6. Sağlık Ekibi İçi İletişim",
     "soru": "Yoğun bir klinikte hekim veya ekip arkadaşınızla bir bakım uygulaması konusunda görüş ayrılığına düşerseniz, hasta yararını koruyarak ortak yolu nasıl bulursunuz?",
     "kriter": ["ekip", "iletişim", "hasta", "yarar", "saygı", "sorarım", "paylaş", "birlikte", "doğru", "güvenlik"], "yasak": ["tartışırım", "karışmam"]},
    {"id": "S7", "tur": "7. Nöbet Stresi ve Zaman Baskısı",
     "soru": "Gece nöbetinde aynı anda birden fazla hastanın acil ihtiyacı oluştuğunda ve üzerinizde sürekli 'hadi hadi' baskısı varken işinizi nasıl yönetirsiniz?",
     "kriter": ["sakin", "soğukkanlı", "öncelik", "acil", "plan", "ekip", "destek", "odak", "hata", "nefes"], "yasak": ["paniklerim", "bırakırım"]}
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
        res = model.transcribe(audio, language="tr", fp16=False, beam_size=2, temperature=0.0, initial_prompt="Merhaba, hemşirelik öğrencisiyim. Hasta güvenliği, empati, klinik bakım, ilaç uygulaması, triyaj, nöbet, ekip çalışması.")
        return res.get("text", "").strip()
    except Exception:
        return ""

def puanla(sozlu_cevaplar):
    sp = {}
    for q in SORULAR:
        t = kucult(sozlu_cevaplar.get(q["id"], ""))
        kelime = len(t.split())
        if kelime == 0:
            sp[q["id"]] = 0
            continue
        if any(kucult(y) in t for y in q["yasak"]):
            sp[q["id"]] = 30
            continue
        eslesen = sum(1 for w in q["kriter"] if kucult(w) in t)
        sp[q["id"]] = min(100, 50 + min(35, eslesen * 9) + min(15, round((kelime / 12) * 15)))
    genel = round(sum(sp.values()) / len(SORULAR), 1)
    gelisim = []
    if sp.get("S1", 0) < 65: gelisim.append("Mesleki motivasyon ve öz tanıtım netliği")
    if sp.get("S2", 0) < 65: gelisim.append("Hasta güvenliği ve kontrol protokolleri bilinci")
    if sp.get("S3", 0) < 65: gelisim.append("Öfkeli hasta yakınıyla sakin iletişim")
    if sp.get("S4", 0) < 65: gelisim.append("Kaygılı hastayı empatik bilgilendirme ve ikna")
    if sp.get("S5", 0) < 65: gelisim.append("Klinik ve bilimsel gelişim planı")
    if sp.get("S6", 0) < 65: gelisim.append("Multidisipliner ekip içi yapıcı iletişim")
    if sp.get("S7", 0) < 65: gelisim.append("Nöbet stresi ve aciliyet önceliklendirmesi")
    return genel, gelisim

st.sidebar.title("📱 Salondan Katılım (QR)")
log_dosya = BASE / "tunel.log"
eslesme = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", log_dosya.read_text(errors="ignore") if log_dosya.exists() else "")
url = st.sidebar.text_input("Genel Yayın Linki:", value=eslesme.group(0) if eslesme else "http://localhost:8501")
st.sidebar.image(qr_olustur(url), caption="Telefon Kamerasını Tutun", width=260)
st.sidebar.markdown(f"**Aktif Link:** [{url}]({url})")

s1, s2, s3 = st.tabs(["🩺 1. AI Sözlü Mülakat (7 Soru)", "🏆 2. Yönetici Paneli", "🎯 3. Hasta İletişimi Arenası (10 Soru)"])

with s1:
    st.subheader("🩺 Hemşirelik Bölümü — AI Sözlü Mülakat (7 Soru)")
    ad = st.text_input("Adınız, Soyadınız ve Sınıfınız (Örn: Elif Kaya - 2. Sınıf):", key="aday_ad")
    if ad:
        for i, q in enumerate(SORULAR, 1):
            st.markdown(f"#### {q['tur']}")
            sahne_gorseli("🩺", q["tur"], "Hemşirelik Klinik ve İletişim Senaryosu", "#0f766e", "#0d9488")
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
        if st.button("✅ 7 Soruluk Mülakatı Tamamla ve Gönder", type="primary"):
            s_cev = {q["id"]: str(st.session_state.get(f"ta_{q['id']}", "")).strip() for q in SORULAR}
            genel, gelisim = puanla(s_cev)
            g_metin = "Geliştirilebilir Yanlar: " + ", ".join(gelisim) if gelisim else "Tüm klinik iletişim ve yetkinlik alanlarında güçlü performans"
            kayit = {"Aday": ad, "Saat": datetime.now().strftime("%H:%M"), "Genel Puan": genel, "Gelisim": g_metin}
            dosya = OUT / f"mul_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9]+', '_', ad)}.json"
            dosya.write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {ad}! Hemşirelik Mülakat Puanınız: {genel}/100")

with s2:
    st.subheader("🏆 Yönetici & Akademisyen Değerlendirme Paneli (%50 AI Mülakat + %50 İletişim Arenası)")
    if st.button("🔄 Tüm Sonuçları Yenile"):
        st.rerun()
    mul_map = {}
    for f in sorted(OUT.glob("*.json")):
        if f.name.startswith("oyun_") or f.name == "iletisim_oyun.json":
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            ak = str(d.get("Aday", d.get("ad", "-"))).strip()
            mul_map[ak.lower()] = (ak, float(d.get("Genel Puan", d.get("genel", 0))), d.get("Gelisim", "-"))
        except Exception:
            pass
    oyun_map = {}
    for of in sorted(OUT.glob("oyun_*.json")):
        try:
            x = json.loads(of.read_text(encoding="utf-8"))
            oa = str(x.get("Oyuncu", "-")).strip()
            o100 = min(100.0, round(float(x.get("Toplam Puan", 0)) / 20.0, 1))
            oyun_map[oa.lower()] = (oa, o100, x.get("Unvan", "-"))
        except Exception:
            pass
    tum = sorted(set(mul_map.keys()).union(set(oyun_map.keys())))
    if tum:
        birlesik = []
        for k in tum:
            ma, mp, mg = mul_map.get(k, ("", 0.0, "AI Mülakatı bekleniyor"))
            oa, op, ou = oyun_map.get(k, ("", 0.0, "-"))
            nihai = round((mp * 0.50) + (op * 0.50), 1)
            birlesik.append({"Aday": ma if ma else oa, "Nihai Ortalama (100)": nihai, "AI Mülakat (100)": mp, "İletişim Arenası (100)": op, "Arena Unvanı": ou, "Geliştirilebilir Yanlar": mg})
        birlesik.sort(key=lambda r: (-r["Nihai Ortalama (100)"], -r["AI Mülakat (100)"]))
        for idx, r in enumerate(birlesik, 1):
            r["Sıra"] = idx
        cols = ["Sıra", "Aday", "Nihai Ortalama (100)", "AI Mülakat (100)", "İletişim Arenası (100)", "Arena Unvanı", "Geliştirilebilir Yanlar"]
        birlesik = [{c: r[c] for c in cols} for r in birlesik]
        lider = next(iter(birlesik))
        st.success(f"🥇 1. SIRA (EN YÜKSEK ORTALAMA): **{lider['Aday']}** — Nihai Ortalama: **{lider['Nihai Ortalama (100)']} / 100**")
        st.dataframe(birlesik, width="stretch", hide_index=True)
    else:
        st.info("Henüz mülakat veya iletişim arenası kaydı bulunmuyor.")
with s3:
    st.subheader("🎯 Hemşirelikte Hasta İletişimi Arenası (10 Soruluk Hızlı Yarışma)")
    st.caption("Klinikte doğru terapötik iletişimi en hızlı seçen canlı podyumda zirveye çıkar!")
    OYUN = [
        {"s": "1. 🏥 Ameliyat Öncesi Kaygı: Yarın sabah ameliyat olacak hasta 'Ya masada kalırsam?' dedi. Terapötik hemşire yanıtı hangisidir?", "o": ["A) Saçmalamayın, herkes ameliyat oluyor!", "B) Ameliyat öncesi böyle endişelenmeniz çok doğal; gelin aklınızdaki soruları birlikte konuşalım", "C) Doktorunuza sorun, ben bilmem", "D) Hiçbir şey olmaz, uyuyun"], "d": 1},
        {"s": "2. 💉 Ağrılı İşlem İletişimi: Damar yolu açarken hastaya ne söylemek güven oluşturur?", "o": ["A) Hiç acımayacak, sinek ısırığı bile değil", "B) Bakmayın, şimdi batırıyorum!", "C) Kısa süreli hafif bir yanma hissedeceksiniz, derin bir nefes alabilirsiniz", "D) Çok hareket ederseniz patlar"], "d": 2},
        {"s": "3. 🤫 Sessizliğin Terapötik Gücü: Kötü bir tetkik sonucu alan hasta yatağında ağlıyor ve susuyor. İlk hamleniz ne olur?", "o": ["A) Hemen konuyu değiştirip şaka yapmak", "B) Yanına oturup peçete uzatmak ve duygusunu yaşaması için yanında sessizce beklemek", "C) Ağlamanın faydası olmadığını söylemek", "D) Odayı hemen terk etmek"], "d": 1},
        {"s": "4. 🚧 İletişim Engeli Tuzağı: Hastaya 'Bence hemen taburcu olup eve gitmelisiniz' demek hangi iletişim engelidir?", "o": ["A) Duygu yansıtma", "B) Öğüt verme / Kendi kararını dayatma", "C) Etkin dinleme", "D) Bilgilendirme"], "d": 1},
        {"s": "5. 👴 Yaşlı Hasta İletişimi: İşitme güçlüğü yaşayan yaşlı bir hastayla iletişim kurarken hangisi doğrudur?", "o": ["A) Kulağına çok yüksek sesle bağırmak", "B) Yüzüne dönük, göz hizasında, tane tane ve anlaşılır cümlelerle konuşmak", "C) Sadece refakatçisiyle konuşup hastayı yok saymak", "D) Arkası dönük konuşmak"], "d": 1},
        {"s": "6. 🧸 Pediatri (Çocuk) Yaklaşımı: Muayeneden korkan 6 yaşındaki bir çocuğa stetoskopu nasıl tanıtırsınız?", "o": ["A) Kıpırdarsan iğne yaparım derim", "B) Önce kendi eline veya oyuncağına dinleterek oyunla korkusunu azaltırım", "C) Zorla tutarak dinlerim", "D) Annesine çocuğunu susturmasını söylerim"], "d": 1},
        {"s": "7. 📋 SBAR Ekip İletişimi: Hekime acil hasta durumunu telefonla bildirirken SBAR tekniğinde ilk ne söylenir?", "o": ["A) Kendi nöbet yorgunluğumuz", "B) Hastanın kimliği ve o anki acil durumu (Situation)", "C) Geçen haftaki tahlilleri", "D) Hasta yakınının mesleği"], "d": 1},
        {"s": "8. 🔒 Hasta Mahremiyeti: Çok yataklı bir odada hastaya pansuman veya bakım yaparken ilk adım nedir?", "o": ["A) Kapıyı açık bırakmak", "B) Paravanı/perdeyi çekerek fiziksel mahremiyeti sağlamak ve hastaya işlem bilgisi vermek", "C) Diğer hastalardan dışarı çıkmalarını istemek", "D) Hızlıca bitirip çıkmak"], "d": 1},
        {"s": "9. 🌉 'Ben Dili' ile Sınır Koyma: Ziyaret saati bittiği halde çıkmayan hasta yakınlarına yapıcı yaklaşım hangisidir?", "o": ["A) Kuralları bilmiyor musunuz, çıkın dışarı!", "B) Hastamızın dinlenmesi ve enfeksiyon riskinin azalması için ziyaret saatine uymamıza destek olmanızı rica ediyorum", "C) Bir daha ziyarete almam", "D) Güvenlik çağırıyorum"], "d": 1},
        {"s": "10. 🏆 Final (Empati vs. Sempati): Hemşirelikte profesyonel empati ne demektir?", "o": ["A) Hastayla birlikte oturup ağlamak", "B) Hastanın yaşadığı korku ve acıyı onun penceresinden anlamak, bunu ona hissettirmek ama profesyonel bakım gücünü korumak", "C) Hastaya acımak", "D) Duyguları tamamen yok saymak"], "d": 1}
    ]
    G_KART = [("🏥","Ameliyat Öncesi Kaygı","Terapötik Güvence","#0f766e","#14b8a6"),("💉","İşlem Bilgilendirme","Dürüst ve Sakin İletişim","#1e3a8a","#2563eb"),("🤫","Sessizliğin Gücü","Duygusal Eşlik","#4c1d95","#7c3aed"),("🚧","İletişim Engelleri","Özerkliğe Saygı","#92400e","#d97706"),("👴","Geriatrik İletişim","Göz Hizası ve Netlik","#065f46","#059669"),("🧸","Pediatrik Yaklaşım","Oyunla Güven İnşası","#86198f","#c026d3"),("📋","Klinik Ekip Dili","SBAR Acil Bildirim","#991b1b","#dc2626"),("🔒","Hasta Mahremiyeti","Etik Bakım İlkesi","#155e75","#06b6d4"),("🌉","Yapıcı Sınır Koyma","Ben Dili Köprüsü","#3730a3","#6366f1"),("🏆","Empati Şampiyonu","Profesyonel Hemşirelik","#b45309","#f59e0b")]
    y_ad = st.text_input("Oyuncu Adın / Sınıfın (Örn: Elif Kaya - 2. Sınıf):", key="arena_ad")
    if y_ad:
        t0 = st.session_state.setdefault("arena_t0", time.time())
        sec = []
        for idx, q in enumerate(OYUN):
            ik, b1, b2, c1, c2 = G_KART[idx % len(G_KART)]
            sahne_gorseli(ik, b1, b2, c1, c2)
            st.markdown(f"**{q['s']}**")
            c = st.radio("İşaretle:", q["o"], key=f"il_{idx}", index=None)
            sec.append(q["o"].index(c) if c else -1)
        if st.button("🚀 Cevapları Gönder ve Podyuma Çık!", type="primary"):
            sure = round(time.time() - t0, 1)
            dogru = sum(1 for i, q in enumerate(OYUN) if sec[i] == q["d"])
            bonus = max(0, round((150 - sure) * 3)) if dogru > 0 else 0
            skor = dogru * 150 + bonus
            unvan = "👑 Efsanevi Klinik İletişim Ustası" if skor >= 1650 else ("🩺 Altın Empati Hemşiresi" if skor >= 1300 else ("⚡ Hızlı Triyaj Lideri" if skor >= 900 else "🌱 Gelişen Sağlık Elçisi"))
            oyun_dosya = OUT / f"oyun_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9]+', '_', y_ad)}.json"
            oyun_dosya.write_text(json.dumps({"Oyuncu": y_ad, "Unvan": unvan, "Toplam Puan": skor, "İsabet": f"{dogru}/10", "Süre": f"{sure} sn"}, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {y_ad}! Unvanın: {unvan} - Puanın: {skor} ({dogru}/10 İsabet, {sure} sn)")
            karne = " - ".join([f"S{i+1}: {'✅' if sec[i]==q['d'] else '❌'}" for i, q in enumerate(OYUN)])
            st.info(f"Anlık Soru Karnen: {karne}")
    podyum_list = []
    for of in sorted(OUT.glob("oyun_*.json")):
        try:
            podyum_list.append(json.loads(of.read_text(encoding="utf-8")))
        except Exception:
            pass
    if podyum_list:
        st.markdown("### 🏅 Canlı Hemşirelik İletişim Ustaları Podyumu")
        sirali = sorted(podyum_list, key=lambda x: -x["Toplam Puan"])
        st.dataframe(sirali, width="stretch", hide_index=True)

