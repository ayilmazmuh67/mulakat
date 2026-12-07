import asyncio, hashlib, io, json, re, time, wave
from datetime import datetime
from math import gcd
from pathlib import Path
import edge_tts, numpy as np, qrcode, streamlit as st, whisper
from scipy.signal import resample_poly

st.set_page_config(page_title="ÇEKO & İşletme — 3 Modüllü AI Mülakat", page_icon="💼", layout="wide")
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

SORULAR_OZEL = [
    {"id": "S1", "tur": "1. Performans ve Disiplin Dengesi", "soru": "Bir çalışan sürekli geç kalıyor ancak performansı yüksek. Nasıl davranırsınız?", "kriter": ["birebir", "görüş", "neden", "dinle", "kural", "adalet", "ekip", "esnek", "çözüm", "denge"], "yasak": ["görmezden gelirim", "kovarım"]},
    {"id": "S2", "tur": "2. Stratejik İkna ve Müzakere", "soru": "Önerinizi kabul etmeyen bir müşteriyi veya yöneticiyi nasıl ikna edersiniz?", "kriter": ["veri", "analiz", "dinle", "ihtiyaç", "fayda", "alternatif", "örnek", "sonuç", "kazan", "iletişim"], "yasak": ["ısrar ederim", "vazgeçerim"]},
    {"id": "S3", "tur": "3. Satış Düşüşü ve Kök Neden Analizi", "soru": "Bir işletmenin satışları düşerse öncelikle neleri incelersiniz?", "kriter": ["müşteri", "pazar", "rakip", "fiyat", "kalite", "pazarlama", "veri", "ekip", "geri bildirim", "talep"], "yasak": ["bilmiyorum", "reklam verir geçerim"]},
    {"id": "S4", "tur": "4. Ekip İçi Çatışma Yönetimi", "soru": "İki çalışan arasındaki anlaşmazlığı nasıl çözersiniz?", "kriter": ["tarafsız", "dinle", "ayrı", "ortak", "iletişim", "empati", "uzlaş", "hedef", "çözüm", "arabulucu"], "yasak": ["taraf tutarım", "karışmam"]},
    {"id": "S5", "tur": "5. Maliyet Optimizasyonu ve Kârlılık", "soru": "Maliyetleri artan bir işletmenin kârlılığını artırmak için ne yaparsınız?", "kriter": ["verimlilik", "israf", "gider", "tedarik", "süreç", "katma değer", "fiyat", "bütçe", "teknoloji", "analiz"], "yasak": ["maaşları keserim", "işçi çıkarırım"]},
    {"id": "S6", "tur": "6. İş Etiği ve Kurumsal İlkeler", "soru": "Yöneticiniz sizden etik bulmadığınız bir uygulamayı yapmanızı isterse nasıl davranırsınız?", "kriter": ["etik", "ilke", "mevzuat", "hukuk", "risk", "açıkla", "alternatif", "kabul etmem", "dürüst", "kurumsal"], "yasak": ["mecburen yaparım", "sorgulamam"]},
    {"id": "S7", "tur": "7. Çalışan Bağlılığı ve Verimlilik", "soru": "Çalışan memnuniyetini ve iş verimliliğini artırmak için ne önerirsiniz?", "kriter": ["takdir", "ödül", "iletişim", "eğitim", "kariyer", "geri bildirim", "esneklik", "motivasyon", "adil", "katılım"], "yasak": ["baskı yaparım", "sadece maaş"]}
]

SORULAR_KAMU = [
    {"id": "K1", "tur": "1. Kamu Hizmeti ve Motivasyon", "soru": "Kendinizi kısaca tanıtır mısınız? Mezun olduktan sonra özel şirketler yerine neden devlet kurumlarında (kamuda) çalışmak istersiniz?", "kriter": ["kamu", "toplum", "fayda", "hizmet", "devlet", "millet", "insan", "etik", "katkı", "yardım"], "yasak": ["sadece garanti", "rahat olduğu için"]},
    {"id": "K2", "tur": "2. Vatandaşla Empati ve Kurallar", "soru": "Kurallar gereği talebi kabul edilemeyen ama çok zor durumda olduğunu söyleyen bir vatandaşa, hem kuralları bozmadan hem de onu kırmadan nasıl yardımcı olursunuz?", "kriter": ["kural", "mevzuat", "empati", "dinle", "açıkla", "sakin", "alternatif", "yönlendir", "saygı", "çözüm"], "yasak": ["kuralı bozarım", "bağırırım", "kovarım"]},
    {"id": "K3", "tur": "3. Adalet ve Eşitlik İlkesi", "soru": "Kamu kurumunda çalışırken çok yakın bir arkadaşınız veya akrabanız sizden sırasında öne geçmeyi isterse ona nasıl davranırsınız?", "kriter": ["eşit", "tarafsız", "adalet", "sıra", "kural", "etik", "reddederim", "açıkla", "hak", "dürüst"], "yasak": ["yardımcı olurum", "öne alırım"]},
    {"id": "K4", "tur": "4. Teknoloji ve Hızlı Hizmet", "soru": "Çalıştığınız devlet dairesinde işlemlerin çok yavaş ilerlediğini ve insanların uzun süre beklediğini gördünüz. İşleri hızlandırmak için ne önerirsiniz?", "kriter": ["dijital", "teknoloji", "hız", "internet", "online", "sıra", "e-devlet", "vatandaş", "kolay", "öneri"], "yasak": ["karışmam", "beklesinler"]},
    {"id": "K5", "tur": "5. Doğruluk ve Kural Dışı İstek", "soru": "Yöneticiniz sizden yasalara veya kurallara aykırı olduğunu bildiğiniz bir işlemi yapmanızı isterse nasıl bir tavır alırsınız?", "kriter": ["kural", "yasa", "aykırı", "bildiririm", "yazılı", "yanlış", "kesinlikle", "dürüst", "etik", "uyarırım"], "yasak": ["hemen yaparım", "sorgulamam"]},
    {"id": "K6", "tur": "6. Kriz ve Zor Zamanlarda Dayanışma", "soru": "Deprem veya sel gibi zor bir kriz anında devlet adına sahada görevlendirildiniz. Panikleyen vatandaşları sakinleştirmek ve düzeni sağlamak için ilk ne yaparsınız?", "kriter": ["sakin", "yardım", "bilgi", "ekip", "öncelik", "iletişim", "plan", "güven", "doğru", "destek"], "yasak": ["paniklerim", "kaçarım"]},
    {"id": "K7", "tur": "7. Gelişim ve Gelecek Hedefi", "soru": "Üniversite hayatınız boyunca kendinizi kamu görevine hazırlamak için neler yapmayı planlıyorsunuz ve gelecekte ülkenize nasıl bir katkı sunmak istersiniz?", "kriter": ["staj", "eğitim", "kitap", "dil", "proje", "araştırma", "katkı", "gelişim", "başarı", "hedef"], "yasak": ["hiçbir şey", "sadece maaş"]}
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
        res = model.transcribe(audio, language="tr", fp16=False, beam_size=2, temperature=0.0, initial_prompt="Merhaba, çalışma ekonomisi ve işletme öğrencisiyim. Performans, verimlilik, maliyet, kârlılık, kamu hizmeti, adalet, dijitalleşme, duygusal zeka.")
        return res.get("text", "").strip()
    except Exception:
        return ""

def puanla_liste(soru_listesi, cevap_map):
    sp = {}
    zayif = []
    for q in soru_listesi:
        t = kucult(cevap_map.get(q["id"], ""))
        kelime = len(t.split())
        if kelime == 0:
            sp[q["id"]] = 0
            zayif.append(q["tur"].split(". ", 1)[-1])
            continue
        if any(kucult(y) in t for y in q["yasak"]):
            sp[q["id"]] = 25
            zayif.append(q["tur"].split(". ", 1)[-1])
            continue
        eslesen = sum(1 for w in q["kriter"] if kucult(w) in t)
        p = min(100, 50 + min(35, eslesen * 9) + min(15, round((kelime / 12) * 15)))
        sp[q["id"]] = p
        if p < 65:
            zayif.append(q["tur"].split(". ", 1)[-1])
    genel = round(sum(sp.values()) / len(soru_listesi), 1)
    return genel, zayif

st.sidebar.title("📱 ÇEKO & İşletme Katılım (QR)")
url = st.sidebar.text_input("Genel Yayın Linki:", value="https://mulakat-iviwlamzptu3qus87zaanz.streamlit.app/")
st.sidebar.image(qr_olustur(url), caption="Telefon Kamerasını Tutun", width=260)
st.sidebar.markdown(f"**Aktif Link:** [{url}]({url})")

s1, s2, s3, s4 = st.tabs(["💼 1. Özel Sektör Mülakat (7 Soru)", "🏛️ 2. Kamu Kariyer Mülakat (7 Soru)", "🧠 3. Duygusal Zeka (EQ) Arenası (7 Soru)", "🏆 4. Yönetici Paneli"])

with s1:
    st.subheader("💼 1. Sınav: Özel Sektör & İK Sözlü Mülakatı (7 Soru)")
    ad1 = st.text_input("Adınız, Soyadınız ve Sınıfınız (Tüm sınavlarda aynı adı yazınız):", key="aday_ozel")
    if ad1:
        for i, q in enumerate(SORULAR_OZEL, 1):
            st.markdown(f"#### {q['tur']}")
            sahne_gorseli("💼", q["tur"], "Özel Sektör Yönetim & İK Senaryosu", "#1e293b", "#334155")
            st.info(q["soru"])
            if st.button(f"🔊 Soruyu Dinle ({i})", key=f"tts_o_{q['id']}"):
                st.audio(asyncio.run(tts_uret(q["soru"])), format="audio/mp3", autoplay=True)
            ses = st.audio_input(f"🎤 Sesli Yanıt Kaydet ({i})", key=f"mic_o_{q['id']}")
            if ses:
                veri = ses.getvalue()
                h = hashlib.md5(veri).hexdigest()
                if st.session_state.get(f"hash_o_{q['id']}") != h:
                    with st.spinner("Türkçe konuşmanız metne dönüştürülüyor..."):
                        st.session_state[f"ta_o_{q['id']}"] = ses_coz(veri)
                        st.session_state[f"hash_o_{q['id']}"] = h
            st.text_area("Yanıtınız:", key=f"ta_o_{q['id']}", height=80)
        if st.button("✅ 1. Sınavı (Özel Sektör) Tamamla ve Kaydet", type="primary"):
            s_cev = {q["id"]: str(st.session_state.get(f"ta_o_{q['id']}", "")).strip() for q in SORULAR_OZEL}
            genel, gelisim = puanla_liste(SORULAR_OZEL, s_cev)
            g_metin = "Özel Sektör Gelişim: " + ", ".join(gelisim) if gelisim else "Özel Sektör: Güçlü"
            kayit = {"Aday": ad1, "Puan": genel, "Gelisim": g_metin}
            (OUT / f"ceko_ozel_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9]+', '_', ad1)}.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {ad1}! 1. Sınav (Özel Sektör) Puanınız: {genel}/100")

with s2:
    st.subheader("🏛️ 2. Sınav: Kamu Kurumları Sözlü Mülakatı (7 Soru)")
    st.caption("1. ve 2. sınıf öğrencilerimiz için hazırlanmıştır. Kendinizi vatandaşlara hizmet veren bir kamu görevlisi olarak hayal ederek yanıtlayınız.")
    ad2 = st.text_input("Adınız, Soyadınız ve Sınıfınız (1. sınavdaki aynı adı yazınız):", key="aday_kamu")
    if ad2:
        for i, q in enumerate(SORULAR_KAMU, 1):
            st.markdown(f"#### {q['tur']}")
            sahne_gorseli("🏛️", q["tur"], "Kamu Hizmeti & Vatandaş Odaklılık Senaryosu", "#0f172a", "#1e3a8a")
            st.info(q["soru"])
            if st.button(f"🔊 Soruyu Dinle ({i})", key=f"tts_k_{q['id']}"):
                st.audio(asyncio.run(tts_uret(q["soru"])), format="audio/mp3", autoplay=True)
            ses = st.audio_input(f"🎤 Sesli Yanıt Kaydet ({i})", key=f"mic_k_{q['id']}")
            if ses:
                veri = ses.getvalue()
                h = hashlib.md5(veri).hexdigest()
                if st.session_state.get(f"hash_k_{q['id']}") != h:
                    with st.spinner("Türkçe konuşmanız metne dönüştürülüyor..."):
                        st.session_state[f"ta_k_{q['id']}"] = ses_coz(veri)
                        st.session_state[f"hash_k_{q['id']}"] = h
            st.text_area("Yanıtınız:", key=f"ta_k_{q['id']}", height=80)
        if st.button("✅ 2. Sınavı (Kamu Mülakatı) Tamamla ve Kaydet", type="primary"):
            k_cev = {q["id"]: str(st.session_state.get(f"ta_k_{q['id']}", "")).strip() for q in SORULAR_KAMU}
            genel, gelisim = puanla_liste(SORULAR_KAMU, k_cev)
            g_metin = "Kamu Gelişim: " + ", ".join(gelisim) if gelisim else "Kamu: Güçlü"
            kayit = {"Aday": ad2, "Puan": genel, "Gelisim": g_metin}
            (OUT / f"ceko_kamu_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9]+', '_', ad2)}.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {ad2}! 2. Sınav (Kamu Mülakatı) Puanınız: {genel}/100")
with s3:
    st.subheader("🧠 3. Sınav: Duygusal Zeka (EQ) Arenası (7 Soru)")
    st.caption("7 iş hayatı senaryosunda doğru EQ tepkisini seçin! Her doğru cevap + Hız Bonusu ile 100 üzerinden puanlanır.")
    OYUN = [
        {"s": "1. 🪞 Öz-Farkındalık: Büyük bir sunuma 5 dakika kala kalbiniz çok hızlı atıyor ve elleriniz titriyor. Yüksek EQ'lu tepki hangisidir?", "o": ["A) Panikleyip sunumu iptal etmek", "B) Heyecanlandığımı fark ediyorum, bu bana önem verdiğimi gösterir; derin nefes alıp odaklanabilirim demek", "C) Ekip arkadaşlarını suçlamak", "D) Hiçbir şey hissetmiyormuş gibi davranmak"], "d": 1},
        {"s": "2. 🧊 Öz-Düzenleme (Dürtü Kontrolü): Yöneticiniz herkesin içinde raporunuzu haksız yere sertçe eleştirdi. İlk hamleniz ne olur?", "o": ["A) Aynı sertlikte anında karşılık vermek", "B) Öfke anında tepki vermeyip sakinleştikten sonra birebir görüşme talep ederek verileri paylaşmak", "C) Toplantıyı terk edip kapıyı çarpmak", "D) Sosyal medyada ima yapmak"], "d": 1},
        {"s": "3. 🧭 Duygusal Empati: Terfi bekleyen ama alamayan iş arkadaşınız masasında sessizce oturuyor. Yüksek EQ yaklaşımı hangisidir?", "o": ["A) Zaten hak etmemiştin demek", "B) Hayal kırıklığı yaşadığını görüyorum, bir kahve içip konuşmak ister misin diyerek yanında olmak", "C) Kendi başarılarını anlatmak", "D) Görmezden gelip yanından geçmek"], "d": 1},
        {"s": "4. 🔥 İçsel Motivasyon: Aylardır üzerinde çalıştığınız proje bütçe kısıtlaması nedeniyle iptal edildi. EQ lideri nasıl toparlanır?", "o": ["A) Artık hiçbir şeye emek vermem demek", "B) Hayal kırıklığını kabul edip bu süreçte öğrenilen becerileri yeni bir projeye aktarmak", "C) Tüm ekibin moralini bozmak", "D) Şirketten soğumak"], "d": 1},
        {"s": "5. 🎭 Sosyal Farkındalık (Ekip İklimi): Toplantıda iki departman arasında gerilim yükseldi ve kimse konuşmuyor. Ortamı nasıl yumuşatırsınız?", "o": ["A) Gerilimi görmezden gelip sunuma devam etmek", "B) Şu an herkesin çok yoğun ve gergin olduğunu hissediyorum, 5 dakika ara verip ortak hedefimize odaklanalım mı demek", "C) Taraf tutup bir grubu eleştirmek", "D) Toplantıyı hemen bitirmek"], "d": 1},
        {"s": "6. ⚖️ Sınır Koyma ve Hayır Diyebilme: İş yükünüz doluyken başka bir birim acil ama önemsiz bir iş istediğinde EQ yaklaşımı hangisidir?", "o": ["A) Kırmamak için kabul edip kendi işlerini aksatmak", "B) İhtiyacınızı anlıyorum ancak şu anki öncelikli teslimlerim nedeniyle buna ancak yarın sabah destek olabilirim demek", "C) Sertçe ben sizin elemanınız değilim demek", "D) Mesajı görüldü bırakıp cevap vermemek"], "d": 1},
        {"s": "7. 🏆 Final (IQ vs. EQ): İş dünyasında yüksek IQ kapıları açarken yüksek EQ neyi sağlar?", "o": ["A) Sadece teknik sınavları geçmeyi", "B) Kriz anlarında duyguları yönetmeyi, güven inşa etmeyi ve ekipleri ortak hedefte birleştirmeyi", "C) Tek başına çalışmayı", "D) Kuralları esnetmeyi"], "d": 1}
    ]
    G_KART = [("🪞","Öz-Farkındalık","Duyguyu Tanıma Gücü","#4c1d95","#7c3aed"),("🧊","Öz-Düzenleme","Öfke ve Dürtü Kontrolü","#1e3a8a","#2563eb"),("🧭","Duygusal Empati","Başkasının Yerine Geçme","#065f46","#059669"),("🔥","İçsel Motivasyon","Yılmazlık ve Toparlanma","#92400e","#d97706"),("🎭","Sosyal Farkındalık","Ekip İklimini Okuma","#0f766e","#14b8a6"),("⚖️","Sağlıklı Sınırlar","Nazikçe Hayır Diyebilme","#86198f","#c026d3"),("🏆","EQ Liderliği","Duygusal Zeka Şampiyonu","#b45309","#f59e0b")]
    y_ad = st.text_input("Adınız, Soyadınız ve Sınıfınız (Diğer sınavlardaki aynı adı yazınız):", key="arena_ad")
    if y_ad:
        t0 = st.session_state.setdefault("arena_t0", time.time())
        sec = []
        for idx, q in enumerate(OYUN):
            ik, b1, b2, c1, c2 = G_KART[idx % len(G_KART)]
            sahne_gorseli(ik, b1, b2, c1, c2)
            st.markdown(f"**{q['s']}**")
            c = st.radio("İşaretle:", q["o"], key=f"eq_{idx}", index=None)
            sec.append(q["o"].index(c) if c else -1)
        if st.button("🚀 3. Sınavı (EQ Arenası) Gönder ve Podyumu Gör", type="primary"):
            sure = round(time.time() - t0, 1)
            dogru = sum(1 for i, q in enumerate(OYUN) if sec[i] == q["d"])
            ham_puan = round((dogru / 7) * 85, 1)
            hiz_bonusu = min(15.0, round(max(0, (120 - sure) / 120) * 15, 1)) if dogru > 0 else 0.0
            puan_100 = min(100.0, round(ham_puan + hiz_bonusu, 1))
            unvan = "👑 Efsanevi EQ & Liderlik Ustası" if puan_100 >= 85 else ("🧠 Altın Empati Stratejisti" if puan_100 >= 70 else ("⚡ Hızlı Duygu Yönetimi Lideri" if puan_100 >= 50 else "🌱 Gelişen EQ Elçisi"))
            oyun_dosya = OUT / f"ceko_eq_{int(time.time()*1000)}_{re.sub(r'[^a-zA-Z0-9]+', '_', y_ad)}.json"
            oyun_dosya.write_text(json.dumps({"Oyuncu": y_ad, "Unvan": unvan, "Puan": puan_100, "İsabet": f"{dogru}/7", "Süre": f"{sure} sn"}, ensure_ascii=False, indent=2), encoding="utf-8")
            st.balloons()
            st.success(f"Tebrikler {y_ad}! Unvanın: {unvan} — 3. Sınav Puanın: {puan_100}/100 ({dogru}/7 İsabet, {sure} sn)")
            karne = " - ".join([f"S{i+1}: {'✅' if sec[i]==q['d'] else '❌'}" for i, q in enumerate(OYUN)])
            st.info(f"Anlık EQ Karnen: {karne}")
    podyum_list = []
    for of in sorted(OUT.glob("ceko_eq_*.json")):
        try:
            d = json.loads(of.read_text(encoding="utf-8"))
            p100 = d.get("Puan", min(100.0, round(float(d.get("Toplam Puan", 0)) / 20.0, 1)))
            podyum_list.append({"Oyuncu": d.get("Oyuncu", "-"), "EQ Puanı (100)": p100, "Unvan": d.get("Unvan", "-"), "İsabet": d.get("İsabet", "-"), "Süre": d.get("Süre", "-")})
        except Exception:
            pass
    if podyum_list:
        st.markdown("### 🏅 Canlı Duygusal Zeka (EQ) Arenası Podyumu")
        sirali = sorted(podyum_list, key=lambda x: -x["EQ Puanı (100)"])
        st.dataframe(sirali, width="stretch", hide_index=True)

with s4:
    st.subheader("🏆 4. Yönetici Değerlendirme Paneli (3 Sınav Eşit Ağırlıklı Ortalama)")
    st.caption("1. Özel Sektör (7 Soru) + 2. Kamu Kariyer (7 Soru) + 3. Duygusal Zeka Arenası (7 Soru) eşit ağırlıkla (%33.3) toplanıp 3'e bölünerek 100 üzerinden hesaplanır.")
    if st.button("🔄 Tüm Sonuçları Yenile"):
        st.rerun()
    ozel_map, kamu_map, eq_map = {}, {}, {}
    for f in sorted(OUT.glob("ceko_ozel_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            ak = str(d.get("Aday", "-")).strip()
            ozel_map[ak.lower()] = (ak, float(d.get("Puan", 0)), d.get("Gelisim", ""))
        except Exception:
            pass
    for f in sorted(OUT.glob("ceko_kamu_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            ak = str(d.get("Aday", "-")).strip()
            kamu_map[ak.lower()] = (ak, float(d.get("Puan", 0)), d.get("Gelisim", ""))
        except Exception:
            pass
    for of in sorted(OUT.glob("ceko_eq_*.json")):
        try:
            x = json.loads(of.read_text(encoding="utf-8"))
            oa = str(x.get("Oyuncu", "-")).strip()
            p100 = float(x.get("Puan", min(100.0, round(float(x.get("Toplam Puan", 0)) / 20.0, 1))))
            eq_map[oa.lower()] = (oa, p100, x.get("Unvan", "-"))
        except Exception:
            pass
    tum = sorted(set(ozel_map.keys()).union(set(kamu_map.keys())).union(set(eq_map.keys())))
    if tum:
        birlesik = []
        for k in tum:
            a1, p1, g1 = ozel_map.get(k, ("", 0.0, "1. Sınav bekleniyor"))
            a2, p2, g2 = kamu_map.get(k, ("", 0.0, "2. Sınav bekleniyor"))
            a3, p3, u3 = eq_map.get(k, ("", 0.0, "-"))
            isim = a1 or a2 or a3
            ort = round((p1 + p2 + p3) / 3.0, 1)
            notlar = " | ".join([n for n in [g1, g2] if n])
            birlesik.append({"Aday": isim, "Genel Ortalama (100)": ort, "1. Özel Sektör (100)": p1, "2. Kamu Mülakat (100)": p2, "3. EQ Arenası (100)": p3, "EQ Unvanı": u3, "Geliştirilebilir Yanlar": notlar})
        birlesik.sort(key=lambda r: -r["Genel Ortalama (100)"])
        for idx, r in enumerate(birlesik, 1):
            r["Sıra"] = idx
        cols = ["Sıra", "Aday", "Genel Ortalama (100)", "1. Özel Sektör (100)", "2. Kamu Mülakat (100)", "3. EQ Arenası (100)", "EQ Unvanı", "Geliştirilebilir Yanlar"]
        birlesik = [{c: r[c] for c in cols} for r in birlesik]
        lider = next(iter(birlesik))
        st.success(f"🥇 1. SIRA (EN YÜKSEK ORTALAMA): **{lider['Aday']}** — Genel Ortalama: **{lider['Genel Ortalama (100)']} / 100**")
        st.dataframe(birlesik, width="stretch", hide_index=True)
    else:
        st.info("Henüz tamamlanan bir sınav kaydı bulunmuyor.")
