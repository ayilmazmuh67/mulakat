import asyncio, hashlib, io, json, re, socket, time, wave
from datetime import datetime
from math import gcd
from pathlib import Path
import edge_tts, numpy as np, qrcode, streamlit as st, whisper
from scipy.signal import resample_poly

st.set_page_config(page_title="Sosyal Hizmetler Tek Yonlu Mulakat", layout="wide")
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
    {"id": "S1", "tur": "1. Tanışma ve Kişisel Profil", "soru": "Kendinizi kısaca tanıtır mısınız?", "kriter": ["merhaba", "adım", "öğrenci", "sınıf", "sosyal hizmet", "iletişim", "insan", "ilgi", "hedef", "ekip"], "yasak": []},
    {"id": "S2", "tur": "2. Başvuru Motivasyonu", "soru": "Sizi bu pozisyona başvurmaya iten şey neydi?", "kriter": ["insan", "yardım", "dokunmak", "empati", "toplum", "adalet", "fayda", "sevgi", "istek", "değer"], "yasak": ["mecburiyet", "öylesine"]},
    {"id": "S3", "tur": "3. Özgüven ve Potansiyel", "soru": "Bu işi yapabileceğinize inanıyor musunuz? Neden yapabileceğinizi düşünüyorsunuz, hiç tecrübeniz yok?", "kriter": ["inanıyorum", "öğren", "açığım", "enerji", "teori", "eğitim", "empati", "dinle", "gönüllü", "geliş"], "yasak": ["yapamam", "bilmiyorum"]},
    {"id": "S4", "tur": "4. Zor Danışan ve Güven İnşası", "soru": "Bir danışan size ilk görüşmede 'Siz de benim sorunumu çözemezsiniz' dedi. Nasıl yanıt verirsiniz?", "kriter": ["anlıyorum", "hak veriyorum", "birlikte", "dinle", "yanınızda", "adım", "güven", "destek", "sabır", "çözüm"], "yasak": ["haklısınız çözemem", "gidin o zaman"]},
    {"id": "S5", "tur": "5. Mesleki Gelişim Planı", "soru": "Sosyal hizmet alanında kendinizi geliştirmek için neler yapmayı planlıyorsunuz?", "kriter": ["staj", "eğitim", "sempozyum", "kitap", "gönüllü", "proje", "saha", "araştırma", "dil", "süpervizyon"], "yasak": ["hiçbir şey"]},
    {"id": "S6", "tur": "6. Empatik İkna ve Somut Örnek", "soru": "Bizim işimiz insanları ikna etmek. İkna edebileceğinizi düşünüyor musunuz? En son kimi, ne konuda ikna ettiniz? Sosyal ya da özel hayatınızdan örnek verebilir misiniz?", "kriter": ["ikna", "arkadaş", "aile", "dinle", "neden", "örnek", "geçen", "konuş", "anlat", "ortak"], "yasak": ["edemem"]},
    {"id": "S7", "tur": "7. Stres ve Baskı Yönetimi", "soru": "Stres ve baskı altında sürekli size 'hadi hadi' diye baskı yapan biri olduğunda işini yapabilecek misin?", "kriter": ["sakin", "soğukkanlı", "odak", "plan", "öncelik", "hata", "iletişim", "nefes", "yönet", "profesyonel"], "yasak": ["bırakırım", "kavga ederim", "paniklerim"]}
]
def kucult(s):
    return s.replace("I", "i").replace("İ", "i").replace("ı", "i").replace("ş", "s").replace("ğ", "g").replace("ü", "u").replace("ö", "o").replace("ç", "c").lower()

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
        res = model.transcribe(audio, language="tr", fp16=False, beam_size=2, temperature=0.0)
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
    if sp.get("S1", 0) < 65: gelisim.append("Öz tanıtım netliği")
    if sp.get("S2", 0) < 65: gelisim.append("Mesleki motivasyon vurgusu")
    if sp.get("S3", 0) < 65: gelisim.append("Öğrenme çevikliği vurgusu")
    if sp.get("S4", 0) < 65: gelisim.append("Dirençli danışanla güven kurma")
    if sp.get("S5", 0) < 65: gelisim.append("Somut mesleki gelişim planı")
    if sp.get("S6", 0) < 65: gelisim.append("Somut örnekle empatik ikna")
    if sp.get("S7", 0) < 65: gelisim.append("Baskı altında soğukkanlılık")
    return genel, gelisim

st.sidebar.title("Salondan Katılım (QR)")
url = st.sidebar.text_input("Genel Yayın Linki:", value="https://trycloudflare.com")
st.sidebar.image(qr_olustur(url), width=260)
st.sidebar.markdown(f"Aktif Link: {url}")
s1, s2, s3 = st.tabs(["1. Tek Yönlü Mülakat (7 Soru)", "2. Yönetici Paneli", "3. İletişim Ustası Oyunu (10 Soru)"])
st.sidebar.title("📱 Salondan Katılım (QR)")
url = st.sidebar.text_input("Genel Yayın Linki:", value="https://streamlit.app")
st.sidebar.image(qr_olustur(url), caption="Telefon Kamerasını Tutun", width=260)
st.sidebar.markdown(f"**Aktif Link:** [{url}]({url})")
s1, s2, s3 = st.tabs(["🩺 1. AI Sözlü Mülakat (7 Soru)", "🏆 2. Yönetici Paneli", "🎯 3. Hasta İletişimi Arenası (10 Soru)"])
with s1:
    st.subheader("🩺 Hemşirelik Bölümü — AI Sözlü Mülakat (7 Soru)")
    ad = st.text_input("Adınız, Soyadınız ve Sınıfınız (Örn: Elif Kaya - 2. Sınıf):", key="aday_ad")
    if ad:
        for i, q in enumerate(SORULAR, 1):
            st.markdown(f"#### {q['tur']}")
            sahne_gorseli("🤝", q["tur"], "Sosyal Hizmet Uzmanı Mülakat Sorusu", "#1e3a8a", "#2563eb")
            st.info(q["soru"])
            if st.button(f"Soruyu Sesli Dinle ({i})", key=f"tts_{q['id']}"):
                st.audio(asyncio.run(tts_uret(q["soru"])), format="audio/mp3", autoplay=True)
            ses = st.audio_input(f"Sesli Yanıt Kaydet ({i})", key=f"mic_{q['id']}")
            if ses:
                veri = ses.getvalue()
                h = hashlib.md5(veri).hexdigest()
                if st.session_state.get(f"hash_{q['id']}") != h:
                    with st.spinner("Türkçe konuşmanız metne dönüştürülüyor..."):
                        st.session_state[f"ta_{q['id']}"] = ses_coz(veri)
                        st.session_state[f"hash_{q['id']}"] = h
            st.text_area("Yanıtınız:", key=f"ta_{q['id']}", height=80)
        if st.button("7 Soruluk Mülakatı Tamamla ve Gönder", type="primary"):
            s_cev = {q["id"]: str(st.session_state.get(f"ta_{q['id']}", "")).strip() for q in SORULAR}
            genel, gelisim = puanla(s_cev)
            g_metin = "Geliştirilebilir Yanlar: " + ", ".join(gelisim) if gelisim else "Tüm alanlarda dengeli ve güçlü performans"
            kayit = {"Aday": ad, "Saat": datetime.now().strftime("%H:%M"), "Genel Puan": genel, "Gelisim": g_metin}
            dosya = OUT / f"{int(time.time())}_{re.sub(r'[a-zA-Z0-9]+', '_', ad)}.json"
            dosya.write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {ad}! Mülakat Puanınız: {genel}/100")

with s2:
    st.subheader("Yönetici Değerlendirme Paneli (%50 AI Mülakat + %50 İletişim Oyunu)")
    if st.button("Tüm Sonuçları Yenile"):
        st.rerun()
    mul_map = {}
    for f in sorted(OUT.glob("*.json")):
        if f.name.startswith("oyun_") or f.name == "iletisim_oyun.json": continue
        d = json.loads(f.read_text(encoding="utf-8"))
        ak = str(d.get("Aday", d.get("ad", "-"))).strip()
        mul_map[ak.lower()] = (ak, float(d.get("Genel Puan", d.get("genel", 0))), d.get("Gelisim", "-"))
    oyun_map = {}
    oyun_f = OUT / "iletisim_oyun.json"
    oyun_tum = json.loads(oyun_f.read_text(encoding="utf-8")) if oyun_f.exists() else []
    for of in sorted(OUT.glob("oyun_*.json")):
        oyun_tum.append(json.loads(of.read_text(encoding="utf-8")))
    if oyun_tum:
        for x in oyun_tum:
            oa = str(x.get("Oyuncu", "-")).strip()
            o100 = min(100.0, round(float(x.get("Toplam Puan", 0)) / 20.0, 1))
            oyun_map[oa.lower()] = (oa, o100, x.get("Unvan", "-"))
    tum = sorted(set(mul_map.keys()).union(set(oyun_map.keys())))
    if tum:
        birlesik = []
        for k in tum:
            ma, mp, mg = mul_map.get(k, ("", 0.0, "AI Mülakatı bekleniyor"))
            oa, op, ou = oyun_map.get(k, ("", 0.0, "-"))
            nihai = round((mp * 0.50) + (op * 0.50), 1)
            birlesik.append({"Aday": ma if ma else oa, "Nihai Ortalama (100)": nihai, "AI Mülakat (100)": mp, "İletişim Oyunu (100)": op, "Arena Unvanı": ou, "Geliştirilebilir Yanlar": mg})
        birlesik.sort(key=lambda r: (-r["Nihai Ortalama (100)"], -r["AI Mülakat (100)"]))
        for idx, r in enumerate(birlesik, 1): r["Sıra"] = idx
        cols = ["Sıra", "Aday", "Nihai Ortalama (100)", "AI Mülakat (100)", "İletişim Oyunu (100)", "Arena Unvanı", "Geliştirilebilir Yanlar"]
        birlesik = [{c: r[c] for c in cols} for r in birlesik]
        lider = next(iter(birlesik))
        st.success(f"1. SIRA (EN YÜKSEK ORTALAMA): {lider['Aday']} - Nihai Ortalama: {lider['Nihai Ortalama (100)']}/100")
        st.dataframe(birlesik, width="stretch", hide_index=True)

with s3:
    st.subheader("Sosyal Hizmette İletişim Ustası Arenası (10 Soruluk Oyun)")
    arena_f = OUT / "iletisim_oyun.json"
    OYUN = [
        {"s": "1. Beden Dili Dedektifi: Danışan kollarını göğsünde kavuşturmuş, sandalyenin ucunda oturuyor ve kapıya bakıyor. Bu beden dili ne söylüyor?", "o": ["A) Çok rahatladım, sohbete hazırım", "B) Kendimi güvende hissetmiyorum, savunmadayım ve gitmek istiyorum", "C) Oda çok soğuk", "D) Sizi çok dikkatli dinliyorum"], "d": 1},
        {"s": "2. Sen Dili Mayını: Öfkeli bir danışana hangi cümleyi kurarsanız iletişim mayınına basmış olursunuz?", "o": ["A) Şu an çok öfkeli olduğunuzu görüyorum", "B) Bu süreci birlikte çözmek istiyorum", "C) Sürekli bağırarak hiçbir yere varamazsınız, sakinleşin!", "D) Sizi dinliyorum, anlatabilirsiniz"], "d": 2},
        {"s": "3. Yansıtma Tekniği: 'Kimse beni anlamıyor, bu dünyada yapayalnızım' diyen bir gence en güçlü yansıtma tepkisi hangisidir?", "o": ["A) Olur mu öyle şey, ailen var ya!", "B) Kendini tamamen anlaşılmamış ve yapayalnız hissediyorsun", "C) Herkesin böyle günleri olur, takma kafana", "D) Bence arkadaş edinmelisin"], "d": 1},
        {"s": "4. Sessizliğin Gücü: Görüşme ortasında danışan ağlamaya başladı ve 15 saniye sustu. İletişim ustası ne yapar?", "o": ["A) Hemen konuyu değiştirip moral verir", "B) Peçete uzatır, göz temasıyla yanında olduğunu hissettirir ve konuşmaya hazır olana kadar bekler", "C) Neden ağladığını art arda sorar", "D) Saatine bakıp sürenin azaldığını hatırlatır"], "d": 1},
        {"s": "5. İletişim Engeli Avı: Danışana 'Senin yerinde olsam hemen o işi bırakırdım' demek hangi iletişim engelidir?", "o": ["A) Empati kurmak", "B) Akıl verme / Yönlendirme (Kendi çözümünü dayatma)", "C) Etkin dinleme", "D) Duygu yansıtma"], "d": 1},
        {"s": "6. Göz Teması Ayarı: Travma yaşamış ve utanan bir danışanla konuşurken ideal göz teması nasıl olmalıdır?", "o": ["A) Hiç göz kırpmadan gözlerinin içine dik dik bakmak", "B) Hiç bakmayıp sürekli bilgisayara bakmak", "C) Yumuşak, yargılamayan ve danışan kaçırdığında baskı kurmayan doğal bir göz teması", "D) Gözlerini kapatıp dinlemek"], "d": 2},
        {"s": "7. Ses Tonu Sihri: Panik halindeki bir danışanı sakinleştirmek için ses tonunuz nasıl olmalıdır?", "o": ["A) Ondan daha yüksek ve hızlı", "B) Yavaş, net, sıcak ve güven veren alçak bir tonda", "C) Çok kısık ve fısıltılı", "D) Sert ve otoriter"], "d": 1},
        {"s": "8. Açık Uçlu Soru Sanatı: Danışanın iç dünyasını açmak için hangi soru sihirli anahtardır?", "o": ["A) Dün akşam kavga mı ettiniz?", "B) Bu olay yaşadığınızda neler hissettiniz ve aklınızdan neler geçti?", "C) Yardım istiyor musunuz, evet mi hayır mı?", "D) Haklı olduğumu düşünmüyor musunuz?"], "d": 1},
        {"s": "9. Ben Dili Ustası: Randevusuna sürekli geç kalan bir danışana yapıcı sınır koyan 'Ben Dili' hangisidir?", "o": ["A) Çok sorumsuzsunuz, hep geç kalıyorsunuz!", "B) Görüşmeye geç başlandığında size ayırdığım süreyi tam kullanamıyorum ve bu durum size yeterince yardımcı olmamı zorlaştırıyor", "C) Bir daha geç gelirseniz almam", "D) Zaman yönetimi bilmiyorsunuz"], "d": 1},
        {"s": "10. Final (Empati vs. Sempati): Empati ile Sempati arasındaki en temel fark nedir?", "o": ["A) İkisi aynı şeydir", "B) Sempati 'Vah vah, çok üzüldüm' diyerek acımaktır; Empati ise onun ayakkabılarını giyip duygusunu anlamak ama kendi sınırını korumaktır", "C) Empati sadece ağlamaktır", "D) Sempati daha profesyoneldir"], "d": 1}
    ]
    G_KART = [("🎭","Beden Dili Analizi","Sözsüz İletişim İpuçları","#4c1d95","#7c3aed"),("💣","İletişim Mayını","Sen Dili vs. Yapıcı Dil","#991b1b","#dc2626"),("🪞","Duygu Yansıtma","Ayna Tekniği Uygulaması","#065f46","#059669"),("🤫","Sessizliğin Gücü","Terapötik Alan Açma","#1e40af","#3b82f6"),("🚧","İletişim Engelleri","Akıl Verme Tuzağı","#92400e","#d97706"),("👀","Göz Teması Ayarı","Güven Veren Bakış","#0f766e","#14b8a6"),("🎙️","Ses Tonu Kontrolü","Kriz Anında Sakinlik","#3730a3","#6366f1"),("🧩","Açık Uçlu Soru","İç Dünyayı Keşfetme","#86198f","#c026d3"),("🌉","Ben Dili Köprüsü","Yapıcı Sınır Koyma","#155e75","#06b6d4"),("🏆","Empati Şampiyonu","Empati ve Sempati Farkı","#b45309","#f59e0b")]
    y_ad = st.text_input("Oyuncu Adın / Takımın:", key="arena_ad")
    if y_ad:
        t0 = st.session_state.setdefault("arena_t0", time.time())
        sec = []
        for idx, q in enumerate(OYUN):
            ik, b1, b2, c1, c2 = G_KART[idx % len(G_KART)]
            sahne_gorseli(ik, b1, b2, c1, c2)
            st.markdown(f"**{q['s']}**")
            c = st.radio("İşaretle:", q["o"], key=f"il_{idx}", index=None)
            sec.append(q["o"].index(c) if c else -1)
        if st.button("Cevapları Gönder ve Podyuma Çık!", type="primary"):
            sure = round(time.time() - t0, 1)
            dogru = sum(1 for i, q in enumerate(OYUN) if sec[i] == q["d"])
            bonus = max(0, round((150 - sure) * 3)) if dogru > 0 else 0
            skor = dogru * 150 + bonus
            unvan = "👑 Efsanevi İletişim Büyücüsü" if skor >= 1650 else ("🎯 Altın Empati Nişancısı" if skor >= 1300 else ("🚀 Hızlı Dinleme Ustası" if skor >= 900 else "🌱 Gelişen İletişim Elçisi"))
            liste = json.loads(arena_f.read_text(encoding="utf-8")) if arena_f.exists() else []
            liste = [x for x in liste if x["Oyuncu"] != y_ad]
            liste.append({"Oyuncu": y_ad, "Unvan": unvan, "Toplam Puan": skor, "İsabet": f"{dogru}/10", "Süre": f"{sure} sn"})
            (OUT / f"oyun_{int(time.time()*1000)}_{re.sub(r'[a-zA-Z0-9]+','_',y_ad)}.json").write_text(json.dumps({"Oyuncu": y_ad, "Unvan": unvan, "Toplam Puan": skor, "İsabet": f"{dogru}/10", "Süre": f"{sure} sn"}, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {y_ad}! Unvanın: {unvan} - Puanın: {skor} ({dogru}/10 İsabet, {sure} sn)")
            karne = " - ".join([f"S{i+1}: {'✅' if sec[i]==q['d'] else '❌'}" for i, q in enumerate(OYUN)])
            st.info(f"Anlık Soru Karnen: {karne}")
    podyum_list = json.loads(arena_f.read_text(encoding="utf-8")) if arena_f.exists() else []
    for of in sorted(OUT.glob("oyun_*.json")):
        podyum_list.append(json.loads(of.read_text(encoding="utf-8")))
    if podyum_list:
        st.markdown("### Canlı İletişim Ustaları Podyumu")
        sirali = sorted(podyum_list, key=lambda x: -x["Toplam Puan"])
        st.dataframe(sirali, width="stretch")
