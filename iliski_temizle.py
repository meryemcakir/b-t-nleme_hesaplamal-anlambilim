
import os, re, json
import pandas as pd

DRIVE = "/content/drive/MyDrive/"
JSONL = DRIVE + "gsm8k_tr_iliskiler.jsonl"
OUT_PQ    = DRIVE + "gsm8k_tr_iliskiler_temiz.parquet"
OUT_JSONL = DRIVE + "gsm8k_tr_iliskiler_temiz.jsonl"

APOS = {"\u2019": "'", "\u2018": "'", "\u0060": "'", "\u02bc": "'", "\u2032": "'", "\u201b": "'"}
def norm(s):
    s = str(s)
    for a, b in APOS.items():
        s = s.replace(a, b)
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def as_list(x):
    return x if isinstance(x, list) else [x]

recs = [json.loads(l) for l in open(JSONL, encoding="utf-8")]
ok = [r for r in recs if r.get("parse_ok") and r.get("yapi")]
print(f">> parse_ok: {len(ok)}/{len(recs)}")

out = []
ham_recover = 0     # yalniz normalize sayesinde eslesen span sayisi
for r in ok:
    soru_n = norm(r["soru"]); soru_raw = str(r["soru"]).lower()
    y = r["yapi"]

    # 1-2) hizalanabilir miktarlar (soruda birebir gecen)
    hizali = {}            # id -> {"metin":..., "deger":...}
    for m in y.get("miktarlar", []):
        mid = m.get("id"); t = m.get("metin")
        if not mid or not t:
            continue
        tn = norm(t)
        if tn and tn in soru_n:
            hizali[mid] = {"metin": t, "metin_norm": tn, "deger": m.get("deger")}
            if tn not in soru_raw and tn.replace("'", "") not in soru_raw:
                ham_recover += 1   # normalize ile kurtarildi

    # 3) her iki ucu hizalanabilen iliskiler -> kenarlar
    #    (hem kaynak hem hedef liste OLABILIR; string olmayan id'leri ele)
    kenarlar = []
    for il in y.get("iliskiler", []):
        heds = [h for h in as_list(il.get("hedef")) if isinstance(h, str)]
        kays = [k for k in as_list(il.get("kaynak")) if isinstance(k, str)]
        for hed in heds:
            if hed not in hizali:
                continue
            for k in kays:
                if k in hizali:
                    kenarlar.append({
                        "tur": il.get("tur"),
                        "kaynak_metin": hizali[k]["metin"],
                        "hedef_metin": hizali[hed]["metin"]})

    # hedef (soru_hedefi) span'i hizalaniyor mu
    hmetin = y.get("soru_hedefi", {}).get("metin", "")
    hedef_metin = hmetin if (norm(hmetin) and norm(hmetin) in soru_n) else None

    out.append({
        "idx": r["idx"], "etiket": r["etiket"], "soru": r["soru"],
        "n_miktar_hizali": len(hizali),
        "n_kenar": len(kenarlar),
        "hedef_hizali": int(hedef_metin is not None),
        "temiz": {"miktarlar": list(hizali.values()),
                  "kenarlar": kenarlar,
                  "hedef_metin": hedef_metin}})

df = pd.DataFrame(out)

# ----------------------------- kapsam raporu -----------------------------
print("\n==================== KAPSAM RAPORU ====================")
print("Toplam (parse_ok)        :", len(df))
print(">=1 hizali miktar         :", int((df["n_miktar_hizali"] >= 1).sum()))
print(">=1 kullanilabilir kenar  :", int((df["n_kenar"] >= 1).sum()),
      f"(%{100*(df['n_kenar']>=1).mean():.0f})")
print(">=2 kenar                 :", int((df["n_kenar"] >= 2).sum()))
print("hedef hizalanan           :", int(df["hedef_hizali"].sum()))
print("ort. hizali miktar        :", round(df["n_miktar_hizali"].mean(), 2))
print("ort. kenar sayisi         :", round(df["n_kenar"].mean(), 2))
print("apostrof normalize ile kurtarilan span:", ham_recover)
# kenar sayisinin sinifa gore degisimi (on-sinyal var mi?)
print("\nKenar sayisi ~ etiket (ort):")
print(df.groupby("etiket")["n_kenar"].mean().round(2).to_string())

# ----------------------------- kaydet -----------------------------
df["temiz_json"] = df["temiz"].apply(lambda t: json.dumps(t, ensure_ascii=False))
df[["idx", "etiket", "soru", "n_miktar_hizali", "n_kenar", "hedef_hizali", "temiz_json"]].to_parquet(OUT_PQ)
with open(OUT_JSONL, "w", encoding="utf-8") as f:
    for _, r in df.iterrows():
        f.write(json.dumps({"idx": int(r["idx"]), "etiket": int(r["etiket"]),
                            "soru": r["soru"], **r["temiz"]}, ensure_ascii=False) + "\n")
print(f"\nKaydedildi:\n  {OUT_PQ}\n  {OUT_JSONL}")
print(">=1 kenar olan ornek orani dusukse, attention adiminin kapsami daralir; yuksekse devam.")