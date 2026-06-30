
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import load_dataset


IN         = "/content/drive/MyDrive/gsm8k_tr_vllm.parquet"
OUT        = "/content/drive/MyDrive/gsm8k_tr_dengeli_etiketli.parquet"
DATASET_ID = "ytu-ce-cosmos/gsm8k_tr"
SEED       = 42
TEST_SIZE  = 256     # test örneği sayısı (gerisi eğitim)
SINIF_BASI = 640     # her sınıftan kaç örnek (None = otomatik: mevcut en küçük sınıf)



df = pd.read_parquet(IN)
fin = df[df["has_think"] == 1].copy()


yanlis = fin[fin["label"] == 0]
dogru  = fin[fin["label"] == 1]
n = min(len(yanlis), len(dogru))
if SINIF_BASI is not None:
    n = min(n, SINIF_BASI)
sel = pd.concat([
    yanlis.sample(n, random_state=SEED),
    dogru.sample(n, random_state=SEED),
])


sel = sel.sample(frac=1, random_state=SEED).reset_index(drop=True)


_, test = train_test_split(
    sel, test_size=TEST_SIZE, stratify=sel["label"], random_state=SEED
)
sel["bolme"] = "egitim"
sel.loc[test.index, "bolme"] = "test"


ds = load_dataset(DATASET_ID, split="train")
qmap = {i: ds[i]["question"] for i in range(len(ds))}
amap = {i: ds[i]["answer"]   for i in range(len(ds))}
sel["soru"]        = sel["idx"].map(qmap)
sel["altin_cozum"] = sel["idx"].map(amap)


out = sel.rename(columns={
    "label":   "etiket",
    "gold":    "altin_cevap",
    "pred":    "model_cevabi",
    "gen_len": "uretim_uzunlugu",
    "gen_text":"uretim_metni",
})
kanon_sutunlar = ["idx", "bolme", "etiket", "soru", "altin_cevap",
                  "model_cevabi", "uretim_uzunlugu", "uretim_metni", "altin_cozum"]
out = out[kanon_sutunlar]
out.to_parquet(OUT)
