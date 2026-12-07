import asyncio, hashlib, io, json, re, time, wave
from datetime import datetime
from math import gcd
from pathlib import Path
import edge_tts, numpy as np, qrcode, streamlit as st, whisper
from scipy.signal import resample_poly

st.set_page_config(page_title="ÇEKO & İşletme AI Sözlü Mülakat", page_icon="💼", layout="wide")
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
    {"id": "S1", "tur": "1. Performans ve Disiplin Dengesi",
     "soru": "Bir çalışan sürekli geç kalıyor ancak performansı yüksek. Nasıl davranırsınız?",
     "kriter": ["birebir", "görüş", "neden", "dinle", "kural", "adalet", "ekip", "esnek", "çözüm", "denge"], "yasak": ["görmezden gelirim", "kovarım"]},
    {"id": "S2", "tur": "2. Stratejik İkna ve Müzakere",
     "soru": "Önerinizi kabul etmeyen bir müşteriyi veya yöneticiyi nasıl ikna edersiniz?",
     "kriter": ["veri", "analiz", "dinle", "ihtiyaç", "fayda", "alternatif", "örnek", "sonuç", "kazan", "iletişim"], "yasak": ["ısrar ederim", "vazgeçerim"]},
    {"id": "S3", "tur": "3. Satış Düşüşü ve Kök Neden Analizi",
     "soru": "Bir işletmenin satışları düşerse öncelikle neleri incelersiniz?",
     "kriter": ["müşteri", "pazar", "rakip", "fiyat", "kalite", "pazarlama", "veri", "ekip", "geri bildirim", "talep"], "yasak": ["bilmiyorum", "reklam verir geçerim"]},
    {"id": "S4", "tur": "4. Ekip İçi Çatışma Yönetimi",
     "soru": "İki çalışan arasındaki anlaşmazlığı nasıl çözersiniz?",
     "kriter": ["tarafsız", "dinle", "ayrı", "ortak", "iletişim", "empati", "uzlaş", "hedef", "çözüm", "arabulucu"], "yasak": ["taraf tutarım", "karışmam"]},
    {"id": "S5", "tur": "5. Maliyet Optimizasyonu ve Kârlılık",
     "soru": "Maliyetleri artan bir işletmenin kârlılığını artırmak için ne yaparsınız?",
     "kriter": ["verimlilik", "israf", "gider", "tedarik", "süreç", "katma değer", "fiyat", "bütçe", "teknoloji", "analiz"], "yasak": ["maaşları keserim", "işçi çıkarırım"]},
    {"id": "S6", "tur": "6. İş Etiği ve Kurumsal İlkeler",
     "soru": "Yöneticiniz sizden etik bulmadığınız bir uygulamayı yapmanızı isterse nasıl davranırsınız?",
     "kriter": ["etik", "ilke", "mevzuat", "hukuk", "risk", "açıkla", "alternatif", "kabul etmem", "dürüst", "kurumsal"], "yasak": ["mecburen yaparım", "sorgulamam"]},
    {"id": "S7", "tur": "7. Çalışan Bağlılığı ve Verimlilik",
     "soru": "Çalışan memnuniyetini ve iş verimliliğini artırmak için ne önerirsiniz?",
     "kriter": ["takdir", "ödül", "iletişim", "eğitim", "kariyer", "geri bildirim", "esneklik", "motivasyon", "adil", "katılım"], "yasak": ["baskı yaparım", "sadece maaş"]}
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
        res = model.transcribe(audio, language="tr", fp16=False, beam_size=2, temperature=0.0, initial_prompt="Merhaba, çalışma ekonomisi ve işletme öğrencisiyim. Performans, verimlilik, maliyet, kârlılık, iş etiği, çatışma yönetimi, duygusal zeka, insan kaynakları.")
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
    if sp.get("S1", 0) < 65: gelisim.append("Kurumsal adalet ile esneklik dengesi")
    if sp.get("S2", 0) < 65: gelisim.append("Veri odaklı ikna ve müzakere dili")
    if sp.get("S3", 0) < 65: gelisim.append("Pazar ve müşteri odaklı kök neden analizi")
    if sp.get("S4", 0) < 65: gelisim.append("Tarafsız arabuluculuk ve çatışma çözümü")
    if sp.get("S5", 0) < 65: gelisim.append("Süreç verimliliği ve stratejik maliyet yönetimi")
    if sp.get("S6", 0) < 65: gelisim.append("Kurumsal etik duruş ve risk iletişimi")
    if sp.get("S7", 0) < 65: gelisim.append("İçsel motivasyon ve İK bağlılık stratejileri")
    return genel, gelisim

st.sidebar.title("📱 ÇEKO & İşletme Katılım (QR)")
url = st.sidebar.text_input("Genel Yayın Linki:", value="https://streamlit.app")
st.sidebar.image(qr_olustur(url), caption="Telefon Kamerasını Tutun", width=260)
st.sidebar.markdown(f"**Aktif Link:** [{url}]({url})")

s1, s2, s3 = st.tabs(["💼 1. AI Sözlü Mülakat (7 Soru)", "🏆 2. Yönetici Paneli", "🧠 3. Duygusal Zeka (EQ) Arenası (10 Soru)"])

with s1:
    st.subheader("💼 ÇEKO & İşletme Bölümü — AI Sözlü Mülakat (7 Soru)")
    ad = st.text_input("Adınız, Soyadınız ve Bölüm/Sınıfınız (Örn: Emre Demir - İşletme 2. Sınıf):", key="aday_ad")
    if ad:
        for i, q in enumerate(SORULAR, 1):
            st.markdown(f"#### {q['tur']}")
            sahne_gorseli("💼", q["tur"], "Kurumsal Yönetim ve İnsan Kaynakları Senaryosu", "#1e293b", "#334155")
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
            g_metin = "Geliştirilebilir Yanlar: " + ", ".join(gelisim) if gelisim else "Tüm yönetsel, analitik ve etik yetkinlik alanlarında güçlü performans"
            kayit = {"Aday": ad, "Saat": datetime.now().strftime("%H:%M"), "Genel Puan": genel, "Gelisim": g_metin}
            dosya = OUT / f"ceko_mul_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9]+', '_', ad)}.json"
            dosya.write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {ad}! ÇEKO & İşletme Mülakat Puanınız: {genel}/100")

with s2:
    st.subheader("🏆 Yönetici & Akademisyen Değerlendirme Paneli (%50 AI Mülakat + %50 Duygusal Zeka Arenası)")
    if st.button("🔄 Tüm Sonuçları Yenile"):
        st.rerun()
    mul_map = {}
    for f in sorted(OUT.glob("ceko_mul_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            ak = str(d.get("Aday", "-")).strip()
            mul_map[ak.lower()] = (ak, float(d.get("Genel Puan", 0)), d.get("Gelisim", "-"))
        except Exception:
            pass
    oyun_map = {}
    for of in sorted(OUT.glob("ceko_eq_*.json")):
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
            birlesik.append({"Aday": ma if ma else oa, "Nihai Ortalama (100)": nihai, "AI Mülakat (100)": mp, "Duygusal Zeka (100)": op, "EQ Unvanı": ou, "Geliştirilebilir Yanlar": mg})
        birlesik.sort(key=lambda r: (-r["Nihai Ortalama (100)"], -r["AI Mülakat (100)"]))
        for idx, r in enumerate(birlesik, 1):
            r["Sıra"] = idx
        cols = ["Sıra", "Aday", "Nihai Ortalama (100)", "AI Mülakat (100)", "Duygusal Zeka (100)", "EQ Unvanı", "Geliştirilebilir Yanlar"]
        birlesik = [{c: r[c] for c in cols} for r in birlesik]
        lider = next(iter(birlesik))
        st.success(f"🥇 1. SIRA (EN YÜKSEK ORTALAMA): **{lider['Aday']}** — Nihai Ortalama: **{lider['Nihai Ortalama (100)']} / 100**")
        st.dataframe(birlesik, width="stretch", hide_index=True)
    else:
        st.info("Henüz ÇEKO & İşletme mülakatı veya Duygusal Zeka arenası kaydı bulunmuyor.")
with s3:
    st.subheader("🧠 İş Hayatında Duygusal Zeka (EQ) Arenası (10 Soruluk Hızlı Yarışma)")
    st.caption("Öz-farkındalık, öfke kontrolü ve empati reflekslerini en hızlı kullanan canlı podyumda zirveye çıkar!")
    OYUN = [
        {"s": "1. 🪞 Öz-Farkındalık: Büyük bir sunuma 5 dakika kala kalbiniz çok hızlı atıyor ve elleriniz titriyor. Yüksek EQ'lu tepki hangisidir?", "o": ["A) Panikleyip sunumu iptal etmek", "B) Heyecanlandığımı fark ediyorum, bu bana önem verdiğimi gösterir; derin nefes alıp odaklanabilirim demek", "C) Ekip arkadaşlarını suçlamak", "D) Hiçbir şey hissetmiyormuş gibi davranmak"], "d": 1},
        {"s": "2. 🧊 Öz-Düzenleme (Dürtü Kontrolü): Yöneticiniz herkesin içinde raporunuzu haksız yere sertçe eleştirdi. İlk hamleniz ne olur?", "o": ["A) Aynı sertlikte anında karşılık vermek", "B) Öfke anında tepki vermeyip sakinleştikten sonra birebir görüşme talep ederek verileri paylaşmak", "C) Toplantıyı terk edip kapıyı çarpmak", "D) Sosyal medyada ima yapmak"], "d": 1},
        {"s": "3. 🧭 Duygusal Empati: Terfi bekleyen ama alamayan iş arkadaşınız masasında sessizce oturuyor. Yüksek EQ yaklaşımı hangisidir?", "o": ["A) Zaten hak etmemiştin demek", "B) Hayal kırıklığı yaşadığını görüyorum, bir kahve içip konuşmak ister misin diyerek yanında olmak", "C) Kendi başarılarını anlatmak", "D) Görmezden gelip yanından geçmek"], "d": 1},
        {"s": "4. 🔥 İçsel Motivasyon: Aylardır üzerinde çalıştığınız proje bütçe kısıtlaması nedeniyle iptal edildi. EQ lideri nasıl toparlanır?", "o": ["A) Artık hiçbir şeye emek vermem demek", "B) Hayal kırıklığını kabul edip bu süreçte öğrenilen becerileri yeni bir projeye aktarmak", "C) Tüm ekibin moralini bozmak", "D) Şirketten soğumak"], "d": 1},
        {"s": "5. 🎭 Sosyal Farkındalık (Ekip İklimi): Toplantıda iki departman arasında gerilim yükseldi ve kimse konuşmuyor. Ortamı nasıl yumuşatırsınız?", "o": ["A) Gerilimi görmezden gelip sunuma devam etmek", "B) Şu an herkesin çok yoğun ve gergin olduğunu hissediyorum, 5 dakika ara verip ortak hedefimize odaklanalım mı demek", "C) Taraf tutup bir grubu eleştirmek", "D) Toplantıyı hemen bitirmek"], "d": 1},
        {"s": "6. 📩 Dijital EQ (E-posta Tuzağı): Çok sinirlendirici bir e-posta aldığınızda en sağlıklı duygusal zeka kuralı nedir?", "o": ["A) Sinirle hemen uzun bir cevap yazıp göndermek", "B) Cevabı taslak olarak yazıp en az 2 saat bekledikten sonra sakin kafayla tekrar okumak", "C) Tüm yöneticileri CC'ye ekleyip şikayet etmek", "D) Büyük harflerle cevap vermek"], "d": 1},
        {"s": "7. 🌱 Gelişim Odaklılık: Performans değerlendirmesinde 'Zaman yönetimi zayıf' geri bildirimi alan yüksek EQ'lu kişi ne yapar?", "o": ["A) Savunmaya geçip bahaneler üretmek", "B) Geri bildirimi kişisel saldırı değil gelişim fırsatı görüp somut plan istemek", "C) Değerlendirmeyi yapan yöneticiye küsmek", "D) İş yükünü başkalarına atmak"], "d": 1},
        {"s": "8. 🤝 Psikolojik Güvenlik: Ekibinizdeki yeni mezun bir çalışan toplantıda yanlış bir fikir söylediğinde lider ne yapmalıdır?", "o": ["A) Böyle saçma fikir mi olur demek", "B) Katkısı için teşekkür edip fikrin hangi yönünün geliştirilebileceğini yapıcı biçimde sormak", "C) Sözünü kesip başkasına geçmek", "D) Gülümseyip geçiştirmek"], "d": 1},
        {"s": "9. ⚖️ Sınır Koyma ve Hayır Diyebilme: İş yükünüz doluyken başka bir birim acil ama önemsiz bir iş istediğinde EQ yaklaşımı hangisidir?", "o": ["A) Kırmamak için kabul edip kendi işlerini aksatmak", "B) İhtiyacınızı anlıyorum ancak şu anki öncelikli teslimlerim nedeniyle buna ancak yarın sabah destek olabilirim demek", "C) Sertçe ben sizin elemanınız değilim demek", "D) Mesajı görüldü bırakıp cevap vermemek"], "d": 1},
        {"s": "10. 🏆 Final (IQ vs. EQ): İş dünyasında yüksek IQ kapıları açarken yüksek EQ neyi sağlar?", "o": ["A) Sadece teknik sınavları geçmeyi", "B) Kriz anlarında duyguları yönetmeyi, güven inşa etmeyi ve ekipleri ortak hedefte birleştirmeyi", "C) Tek başına çalışmayı", "D) Kuralları esnetmeyi"], "d": 1}
    ]
    G_KART = [("🪞","Öz-Farkındalık","Duyguyu Tanıma Gücü","#4c1d95","#7c3aed"),("🧊","Öz-Düzenleme","Öfke ve Dürtü Kontrolü","#1e3a8a","#2563eb"),("🧭","Duygusal Empati","Başkasının Yerine Geçme","#065f46","#059669"),("🔥","İçsel Motivasyon","Yılmazlık ve Toparlanma","#92400e","#d97706"),("🎭","Sosyal Farkındalık","Ekip İklimini Okuma","#0f766e","#14b8a6"),("📩","Dijital EQ","Sakin İletişim Refleksi","#991b1b","#dc2626"),("🌱","Gelişim Zihniyeti","Eleştiriyi Güce Çevirme","#155e75","#06b6d4"),("🤝","Psikolojik Güvenlik","Kapsayıcı Liderlik","#3730a3","#6366f1"),("⚖️","Sağlıklı Sınırlar","Nazikçe Hayır Diyebilme","#86198f","#c026d3"),("🏆","EQ Liderliği","Duygusal Zeka Şampiyonu","#b45309","#f59e0b")]
    y_ad = st.text_input("Oyuncu Adın / Bölümün (Örn: Emre Demir - İşletme 2):", key="arena_ad")
    if y_ad:
        t0 = st.session_state.setdefault("arena_t0", time.time())
        sec = []
        for idx, q in enumerate(OYUN):
            ik, b1, b2, c1, c2 = G_KART[idx % len(G_KART)]
            sahne_gorseli(ik, b1, b2, c1, c2)
            st.markdown(f"**{q['s']}**")
            c = st.radio("İşaretle:", q["o"], key=f"eq_{idx}", index=None)
            sec.append(q["o"].index(c) if c else -1)
        if st.button("🚀 EQ Yanıtlarını Gönder ve Podyuma Çık!", type="primary"):
            sure = round(time.time() - t0, 1)
            dogru = sum(1 for i, q in enumerate(OYUN) if sec[i] == q["d"])
            bonus = max(0, round((150 - sure) * 3)) if dogru > 0 else 0
            skor = dogru * 150 + bonus
            unvan = "👑 Efsanevi EQ & Liderlik Ustası" if skor >= 1650 else ("🧠 Altın Empati Stratejisti" if skor >= 1300 else ("⚡ Hızlı Duygu Yönetimi Lideri" if skor >= 900 else "🌱 Gelişen EQ Elçisi"))
            oyun_dosya = OUT / f"ceko_eq_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9]+', '_', y_ad)}.json"
            oyun_dosya.write_text(json.dumps({"Oyuncu": y_ad, "Unvan": unvan, "Toplam Puan": skor, "İsabet": f"{dogru}/10", "Süre": f"{sure} sn"}, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {y_ad}! Unvanın: {unvan} - Puanın: {skor} ({dogru}/10 İsabet, {sure} sn)")
            karne = " - ".join([f"S{i+1}: {'✅' if sec[i]==q['d'] else '❌'}" for i, q in enumerate(OYUN)])
            st.info(f"Anlık EQ Karnen: {karne}")
    podyum_list = []
    for of in sorted(OUT.glob("ceko_eq_*.json")):
        try:
            podyum_list.append(json.loads(of.read_text(encoding="utf-8")))
        except Exception:
            pass
    if podyum_list:
        st.markdown("### 🏅 Canlı ÇEKO & İşletme Duygusal Zeka (EQ) Podyumu")
        sirali = sorted(podyum_list, key=lambda x: -x["Toplam Puan"])
        st.dataframe(sirali, width="stretch", hide_index=True)
