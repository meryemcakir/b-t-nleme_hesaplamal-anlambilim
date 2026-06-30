import os
import re
import pandas as pd
from datasets import load_dataset
from vllm import LLM, SamplingParams
OUTPUT_PATH = "data/gsm8k_tr_vllm.parquet"
MODEL_ID = "ytu-ce-cosmos/Turkish-Gemma-9b-T1"
DATASET_ID = "ytu-ce-cosmos/gsm8k_tr"
NUM_SAMPLES = 100
MAX_TOKENS = 4096
CHUNK_SIZE = 100
MAX_MODEL_LEN = 5120
SEED = 42
NUM_PATTERN = re.compile(r"-?\d[\d.,]*")
def rakamlari_temizle(s):
    return s.strip().replace(" ", "").replace(".", "").replace(",", "")
def gercek_cevabi_cek(cevap_metni):
    hedef = cevap_metni.split("####")[-1] if "####" in cevap_metni else cevap_metni
    eslesmeler = NUM_PATTERN.findall(hedef)
    return rakamlari_temizle(eslesmeler[-1]) if eslesmeler else None
def modelin_cevabini_cek(uretilen_metin):
    hedef = uretilen_metin.split("</think>")[-1] if "</think>" in uretilen_metin else uretilen_metin
    eslesmeler = NUM_PATTERN.findall(hedef)
    return rakamlari_temizle(eslesmeler[-1]) if eslesmeler else None
def main():
    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_model_len=MAX_MODEL_LEN,
        seed=SEED
    )
    uretim_ayarlari = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        max_tokens=MAX_TOKENS,
        seed=SEED
    )
    ds = load_dataset(DATASET_ID, split="train")
    toplam_soru = min(NUM_SAMPLES, len(ds))
    satirlar = []
    biten_sorular = set()
    if os.path.exists(OUTPUT_PATH):
        eski_kayit = pd.read_parquet(OUTPUT_PATH)
        satirlar = eski_kayit.to_dict("records")
        biten_sorular = set(eski_kayit["idx"].astype(int).tolist())
    kalan_sorular = [j for j in range(toplam_soru) if j not in biten_sorular]
    for i in range(0, len(kalan_sorular), CHUNK_SIZE):
        mevcut_parti = kalan_sorular[i:i + CHUNK_SIZE]
        mesajlar = [[{"role": "user", "content": ds[j]["question"]}] for j in mevcut_parti]
        ciktilar = llm.chat(mesajlar, uretim_ayarlari)
        for j, cikti in zip(mevcut_parti, ciktilar):
            uretilen = cikti.outputs[0].text
            gercek = gercek_cevabi_cek(ds[j]["answer"])
            tahmin = modelin_cevabini_cek(uretilen)
            satirlar.append({
                "idx": j,
                "gold": gercek,
                "pred": tahmin,
                "label": int(tahmin is not None and gercek is not None and tahmin == gercek),
                "has_think": int("</think>" in uretilen),
                "gen_len": len(cikti.outputs[0].token_ids),
                "gen_text": uretilen
            })
        pd.DataFrame(satirlar).to_parquet(OUTPUT_PATH)
if __name__ == "__main__":
    main()