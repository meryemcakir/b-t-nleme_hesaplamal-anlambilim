import os
import gc
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import antropy as ant

INPUT_PATH = "/content/drive/MyDrive/gsm8k_tr_vllm.parquet"
OUTPUT_PATH = "/content/drive/MyDrive/gsm8k_tr_features_v2.parquet"
MODEL_ID = "ytu-ce-cosmos/Turkish-Gemma-9b-T1"
DATASET_ID = "ytu-ce-cosmos/gsm8k_tr"
ATTN_MAX_LEN = 2048
N_CURVE = 40
TOPK = 5
SEED = 42
OP = set("+-*/=%x×÷")

veri = pd.read_parquet(INPUT_PATH)
tamamlanan = veri[veri["has_think"] == 1]
yanlislar = tamamlanan[tamamlanan["label"] == 0]
dogrular = tamamlanan[tamamlanan["label"] == 1]
ornek_sayisi = min(len(yanlislar), len(dogrular))

secilenler = pd.concat([
    yanlislar.sample(ornek_sayisi, random_state=SEED),
    dogrular.sample(ornek_sayisi, random_state=SEED)
])
secilenler = secilenler.sample(frac=1, random_state=SEED).reset_index(drop=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    attn_implementation="eager"
).to("cuda")
model.config.use_cache = False
model.eval()

veriseti = load_dataset(DATASET_ID, split="train")

def tam_girdi_ids_olustur(soru, uretilen_metin):
    istem_metni = tokenizer.apply_chat_template(
        [{"role": "user", "content": soru}],
        tokenize=False,
        add_generation_prompt=True
    )
    istem_ids = tokenizer(
        istem_metni,
        add_special_tokens=False,
        return_tensors="pt"
    ).input_ids[0]

    cevap_ids = tokenizer(
        uretilen_metin,
        add_special_tokens=False,
        return_tensors="pt"
    ).input_ids[0]

    return torch.cat([istem_ids, cevap_ids]), len(istem_ids)

def egri_ozellikleri(egri):
    dizi = np.asarray(egri, float)
    sonuc = {}

    try:
        sonuc["perm_ent"] = float(ant.perm_entropy(dizi, order=3, normalize=True))
    except Exception:
        sonuc["perm_ent"] = np.nan

    try:
        sonuc["samp_ent"] = float(ant.sample_entropy(dizi))
    except Exception:
        sonuc["samp_ent"] = np.nan

    try:
        sonuc["dfa"] = float(ant.detrended_fluctuation(dizi))
    except Exception:
        sonuc["dfa"] = np.nan

    sonuc["curve_std"] = float(dizi.std())
    sonuc["curve_mac"] = float(np.abs(np.diff(dizi)).mean()) if len(dizi) > 1 else np.nan
    return sonuc

def capa_istatistikleri(katman_dikkati, sayisal_mi):
    satir = katman_dikkati / katman_dikkati.sum(-1, keepdim=True).clamp_min(1e-12)
    entropi = -(satir * satir.clamp_min(1e-12).log()).sum(-1)
    renyi = -satir.pow(2).sum(-1).clamp_min(1e-12).log()
    maksimum = satir.max(-1).values
    ust_toplam = satir.topk(min(TOPK, satir.shape[-1]), -1).values.sum(-1)
    basa_yigma = satir[:, 0]
    sayisal_toplam = satir[:, sayisal_mi].sum(-1)
    return entropi, renyi, maksimum, ust_toplam, basa_yigma, sayisal_toplam

def ozellik_cikar(tam_ids, istem_uzunlugu):
    ids = tam_ids[:ATTN_MAX_LEN]
    toplam_uzunluk = ids.shape[0]
    soru_ani = min(istem_uzunlugu - 1, toplam_uzunluk - 1)
    cevap_ani = toplam_uzunluk - 1

    sayisal_mi = torch.zeros(toplam_uzunluk, dtype=torch.bool)
    for i in range(min(istem_uzunlugu, toplam_uzunluk)):
        parcacik = tokenizer.decode([int(ids[i])])
        if any(harf.isdigit() for harf in parcacik) or any(isaret in parcacik for isaret in OP):
            sayisal_mi[i] = True

    with torch.no_grad():
        dikkatler = model(
            ids.unsqueeze(0).to("cuda"),
            output_attentions=True,
            use_cache=False
        ).attentions

    katman_sayisi = len(dikkatler)
    kafa_sayisi = dikkatler[0].shape[1]

    soru_bloku = {ad: torch.zeros(katman_sayisi, kafa_sayisi) for ad in "ent ren mx tk sk g".split()}
    cevap_bloku = {ad: torch.zeros(katman_sayisi, kafa_sayisi) for ad in "ent ren mx tk sk g".split()}

    nokta_dizisi = np.unique(np.linspace(soru_ani, cevap_ani, N_CURVE).astype(int))
    egri = np.zeros(len(nokta_dizisi))

    for katman_no, dikkat in enumerate(dikkatler):
        agirlik = dikkat[0].float()

        for konum, depo in [(soru_ani, soru_bloku), (cevap_ani, cevap_bloku)]:
            e, r, m, t, s, g = capa_istatistikleri(agirlik[:, konum, :], sayisal_mi)
            depo["ent"][katman_no] = e
            depo["ren"][katman_no] = r
            depo["mx"][katman_no] = m
            depo["tk"][katman_no] = t
            depo["sk"][katman_no] = s
            depo["g"][katman_no] = g

        egri_kismi = agirlik[:, nokta_dizisi, :]
        egri_kismi = egri_kismi / egri_kismi.sum(-1, keepdim=True).clamp_min(1e-12)
        egri += egri_kismi[:, :, sayisal_mi].sum(-1).mean(0).cpu().numpy()

    egri /= katman_sayisi
    soru_numpy = {ad: deger.numpy() for ad, deger in soru_bloku.items()}
    cevap_numpy = {ad: deger.numpy() for ad, deger in cevap_bloku.items()}
    kayma = cevap_numpy["g"] - soru_numpy["g"]

    ozellikler = {}

    for onek, blok in [("q", soru_numpy), ("a", cevap_numpy)]:
        for katman_no in range(katman_sayisi):
            for kafa_no in range(kafa_sayisi):
                ozellikler[f"{onek}_L{katman_no}_H{kafa_no}_ent"] = blok["ent"][katman_no, kafa_no]
                ozellikler[f"{onek}_L{katman_no}_H{kafa_no}_renyi2"] = blok["ren"][katman_no, kafa_no]
                ozellikler[f"{onek}_L{katman_no}_H{kafa_no}_max"] = blok["mx"][katman_no, kafa_no]
                ozellikler[f"{onek}_L{katman_no}_H{kafa_no}_topk"] = blok["tk"][katman_no, kafa_no]
                ozellikler[f"{onek}_L{katman_no}_H{kafa_no}_sink"] = blok["sk"][katman_no, kafa_no]

    for ad, aralik in {
        "erken": slice(0, katman_sayisi // 3),
        "orta": slice(katman_sayisi // 3, 2 * katman_sayisi // 3),
        "gec": slice(2 * katman_sayisi // 3, katman_sayisi)
    }.items():
        ozellikler[f"drift_{ad}_mean"] = float(kayma[aralik].mean())
        ozellikler[f"drift_{ad}_min"] = float(kayma[aralik].min())

    ozellikler.update(egri_ozellikleri(egri))
    return ozellikler

if os.path.exists(OUTPUT_PATH):
    kayitlar = pd.read_parquet(OUTPUT_PATH).to_dict("records")
    bitenler = set(int(k["idx"]) for k in kayitlar)
else:
    kayitlar = []
    bitenler = set()

for _, satir in secilenler.iterrows():
    if int(satir["idx"]) in bitenler:
        continue

    soru = veriseti[int(satir["idx"])]["question"]
    tam_ids, istem_uzunlugu = tam_girdi_ids_olustur(soru, satir["gen_text"])
    ozellik = ozellik_cikar(tam_ids, istem_uzunlugu)
    ozellik.update({
        "idx": int(satir["idx"]),
        "label": int(satir["label"])
    })
    kayitlar.append(ozellik)

    del tam_ids
    gc.collect()
    torch.cuda.empty_cache()

    if len(kayitlar) % 50 == 0:
        pd.DataFrame(kayitlar).to_parquet(OUTPUT_PATH)

pd.DataFrame(kayitlar).to_parquet(OUTPUT_PATH)
