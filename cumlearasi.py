
import os, re, time, torch
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception as e:
    print("mount atlandi:", e)

DRIVE = "/content/drive/MyDrive/"
DENGE = DRIVE + "gsm8k_tr_dengeli_etiketli.parquet"   # idx, soru, uretim_metni, etiket
OUT   = DRIVE + "gsm8k_tr_flow_kanon.parquet"
MODEL_ID = "ytu-ce-cosmos/Turkish-Gemma-9b-T1"
MAX_LEN, L, H = 1792, 42, 16
CHUNK = 25
EPS = 1e-12


def cumlelere_bol(metin):
    """V6 ile birebir: noktalama + newline; ondalik sayi korumali."""
    sinirlar = []
    for m in re.finditer(r"\n|[.!?:]", metin):
        i, ch = m.start(), metin[m.start()]
        if ch in ".:" and 0 < i < len(metin) - 1 and metin[i-1].isdigit() and metin[i+1].isdigit():
            continue
        sinirlar.append(i + 1)
    sinirlar.append(len(metin))
    parcalar, onceki = [], 0
    for b in sinirlar:
        if metin[onceki:b].strip():
            parcalar.append((onceki, b))
        onceki = b
    return parcalar


tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda",
    attn_implementation="eager").eval()
print(">> Model yuklendi:", next(model.parameters()).device)

dn = pd.read_parquet(DENGE)[["idx", "etiket", "soru", "uretim_metni"]]

# --- RESUME ---
if os.path.exists(OUT):
    prev = pd.read_parquet(OUT)
    rows = prev.to_dict("records")
    done = set(int(x) for x in prev["idx"])
    print(">> devam:", len(done), "ornek bitmis")
else:
    rows, done = [], set()
todo = dn[~dn["idx"].isin(done)]
print(">> yapilacak:", len(todo), "ornek")

t0 = time.time()
for cnt, (_, r) in enumerate(todo.iterrows(), 1):
    full_text = f'{r["soru"]}\n{r["uretim_metni"]}'
    soru_cumle = len(cumlelere_bol(str(r["soru"])))
    spans = cumlelere_bol(full_text)
    S = len(spans)

    enc = tok(full_text, return_offsets_mapping=True, truncation=True,
              max_length=MAX_LEN, return_tensors="pt")
    offs = enc.pop("offset_mapping")[0].tolist()
    ids = enc["input_ids"].to("cuda")
    T = ids.shape[1]

    # token -> cumle haritasi
    tok2sent = np.full(T, -1, int)
    for ti, (s, e) in enumerate(offs):
        if s == e:
            continue
        for si, (ss, se) in enumerate(spans):
            if ss <= s < se:
                tok2sent[ti] = si
                break
    # gercekte kac cumle token'a dustu (truncation sonrasi)
    S_eff = int(tok2sent.max()) + 1 if (tok2sent >= 0).any() else 0

    rec = {"idx": int(r["idx"]), "etiket": int(r["etiket"]),
           "n_cumle": int(S_eff), "soru_cumle": int(soru_cumle)}

    if S_eff < 2:
        for l in range(L):
            for h in range(H):
                for f in ["rec", "anch", "flowent", "target"]:
                    rec[f"{f}_L{l}_H{h}"] = 0.0
        rows.append(rec)
    else:
        # Q: S_eff x T (cumle-token, satir-normalize)
        Q = torch.zeros(S_eff, T, device="cuda")
        for si in range(S_eff):
            ix = np.where(tok2sent == si)[0]
            if len(ix):
                Q[si, torch.tensor(ix, device="cuda")] = 1.0 / len(ix)
        Qt = Q.t()                                   # T x S_eff
        sk = soru_cumle - 1                           # soru koku (son soru cumlesi)
        with torch.no_grad():
            out = model(ids, output_attentions=True)
        feats = {f: np.zeros((L, H), np.float32) for f in ["rec", "anch", "flowent", "target"]}
        ii = torch.arange(1, S_eff, device="cuda")
        for l in range(L):
            A = out.attentions[l][0].float()          # H x T x T
            M = torch.tril(torch.matmul(torch.matmul(Q.unsqueeze(0), A), Qt.unsqueeze(0)))  # H x S x S
            rs = M.sum(-1, keepdim=True); rs[rs == 0] = 1.0
            Mn = M / rs
            feats["rec"][l]  = Mn[:, ii, ii - 1].mean(-1).cpu().numpy()
            feats["anch"][l] = Mn[:, 1:, 0].mean(-1).cpu().numpy()
            rowent = -(Mn * (Mn + EPS).log()).sum(-1)         # H x S
            feats["flowent"][l] = rowent.mean(-1).cpu().numpy()
            if S_eff > soru_cumle and 0 <= sk < S_eff:
                feats["target"][l] = Mn[:, soru_cumle:S_eff, sk].mean(-1).cpu().numpy()
            # else target=0 (zaten sifir)
        del out
        torch.cuda.empty_cache()
        for l in range(L):
            for h in range(H):
                for f in ["rec", "anch", "flowent", "target"]:
                    rec[f"{f}_L{l}_H{h}"] = float(feats[f][l, h])
        rows.append(rec)

    if cnt % CHUNK == 0:
        pd.DataFrame(rows).to_parquet(OUT)
        print(f"  {len(rows)} ornek | {time.time()-t0:.0f} sn | son S={S_eff}, T={T}")

pd.DataFrame(rows).to_parquet(OUT)
df = pd.DataFrame(rows)
