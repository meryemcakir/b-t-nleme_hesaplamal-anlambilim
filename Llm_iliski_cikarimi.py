"""
LLM TABANLI ILISKISEL YAPI CIKARIMI  (prototip / de-risk)
=========================================================
Her Turkce matematik sorusunu bir LLM'e verip varliklar/miktarlar/iliskileri
JSON olarak cikarir. Amac: tam cikarima girmeden once
  (a) JSON semasi temiz cikiyor mu,
  (b) "metin" alanlari soruda BIREBIR geciyor mu (token hizalamasi calisir mi)
gormek.

Kurulum (Colab):  !pip -q install anthropic datasets
  ve API anahtarini ayarla:  import os; os.environ["ANTHROPIC_API_KEY"]="..."
  (OpenAI vb. kullanacaksan llm_cagir() fonksiyonunu degistir.)

NOT: Ayristirici olarak cosmos-T1 DEGIL, guclu bir DIS model kullan
     (incelenen modelle parse etmek dolayli dongusellik olur).
"""
import os, re, json
from datasets import load_dataset

# ----------------------------- LLM cagrisi (degistirilebilir) -----------------------------
import anthropic
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
MODEL = "claude-sonnet-4-6"          # guncel/guclu bir model sec

SISTEM = (
    "Sen Turkce matematik problemlerini yapisal olarak ayristiran bir araçsin. "
    "Verilen soruyu oku; varliklari, miktarlari ve aralarindaki anlamsal iliskileri cikar. "
    "SADECE gecerli JSON dondur — aciklama, markdown, ``` KULLANMA. "
    "Her miktar ve varlik icin 'metin' alani, sorudaki BIREBIR yuzey ifadesi olmalidir "
    "(token hizalamasi icin kritik). Sema:\n"
    '{\n'
    '  "varliklar":   [{"id":"v1","ad":"...","sahip":"..."}],\n'
    '  "miktarlar":   [{"id":"m1","deger":<sayi>,"varlik":"v1","metin":"<soruda birebir>"}],\n'
    '  "iliskiler":   [{"tur":"azalma|artma|carpim|toplam|...","aciklama":"...",'
    '"kaynak":"m1","hedef":"m2"}],\n'
    '  "soru_hedefi": {"metin":"<soruda birebir>","ne":"..."}\n'
    "}"
)

ORNEK_SORU = "Ali'nin 5 elmasi vardi. Veli'ye 2 elma verdi. Ali'nin kac elmasi kaldi?"
ORNEK_JSON = {
    "varliklar": [{"id": "v1", "ad": "elma", "sahip": "Ali"}],
    "miktarlar": [
        {"id": "m1", "deger": 5, "varlik": "v1", "metin": "5 elma"},
        {"id": "m2", "deger": 2, "varlik": "v1", "metin": "2 elma"}],
    "iliskiler": [
        {"tur": "azalma", "aciklama": "Ali Veli'ye verdi", "kaynak": "m1", "hedef": "m2"}],
    "soru_hedefi": {"metin": "kac elmasi kaldi", "ne": "Ali'nin kalan elma sayisi"}}

def llm_cagir(soru):
    msg = client.messages.create(
        model=MODEL, max_tokens=1024, temperature=0, system=SISTEM,
        messages=[
            {"role": "user", "content": f"Soru: {ORNEK_SORU}"},
            {"role": "assistant", "content": json.dumps(ORNEK_JSON, ensure_ascii=False)},
            {"role": "user", "content": f"Soru: {soru}"}])
    return msg.content[0].text

def json_ayikla(txt):
    txt = txt.strip().replace("```json", "").replace("```", "").strip()
    i, j = txt.find("{"), txt.rfind("}")
    return json.loads(txt[i:j + 1])

def metin_dogrula(soru, parsed):
    """Tum 'metin' alanlari soruda birebir geciyor mu? (hizalama on-kontrolu)"""
    s = soru.lower()
    sorun = []
    for m in parsed.get("miktarlar", []):
        t = str(m.get("metin", "")).lower()
        if t and t not in s:
            sorun.append(f"miktar metni soruda yok: '{m.get('metin')}'")
    hedef = parsed.get("soru_hedefi", {}).get("metin", "").lower()
    if hedef and hedef not in s:
        sorun.append(f"soru_hedefi metni soruda yok: '{parsed['soru_hedefi']['metin']}'")
    return sorun

# ----------------------------- prototip: birkaç soruda dene -----------------------------
ds = load_dataset("ytu-ce-cosmos/gsm8k_tr", split="train")
ornek_idx = [0, 1, 2, 5, 10]            # birkaç ornek; sonra 1280'e olceklersin

basari, toplam = 0, 0
for i in ornek_idx:
    soru = ds[i]["question"]
    print("=" * 70)
    print(f"[idx {i}] {soru[:140]}")
    try:
        parsed = json_ayikla(llm_cagir(soru))
        print(json.dumps(parsed, ensure_ascii=False, indent=2))
        sorunlar = metin_dogrula(soru, parsed)
        if sorunlar:
            print(">> HIZALAMA UYARISI:", "; ".join(sorunlar))
        else:
            print(">> Hizalama OK (tum metinler soruda birebir geciyor).")
            basari += 1
        toplam += 1
    except Exception as e:
        print(">> PARSE HATASI:", e); toplam += 1

