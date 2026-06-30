
import os, json, time, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception as e:
    print("mount atlandi:", e)

DRIVE = "/content/drive/MyDrive/"
TEMIZ = DRIVE + "gsm8k_tr_iliskiler_temiz.parquet"     # miktarlar + kenarlar (LLM span'leri)
DENGE = DRIVE + "gsm8k_tr_dengeli_etiketli.parquet"    # idx, soru, uretim_metni, etiket
OUT   = DRIVE + "gsm8k_tr_sadakat_sontoken.parquet"
MODEL_ID = "ytu-ce-cosmos/Turkish-Gemma-9b-T1"
MAXLEN, L, H = 2048, 42, 16
CHUNK = 25
APOS = {"\u2019": "'", "\u2018": "'", "\u0060": "'", "\u02bc": "'", "\u2032": "'", "\u201b": "'"}

print(">> Model yukleniyor...")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda",
    attn_implementation="eager").eval()       # eager: output_attentions icin sart
print(">> Model yuklendi:", next(model.parameters()).device)

tz = pd.read_parquet(TEMIZ)
dn = pd.read_parquet(DENGE)[["idx", "soru", "uretim_metni"]]
tz = tz.merge(dn, on="idx", how="left", suffixes=("", "_d"))


def build_full(q, g):
    p = tok.apply_chat_template([{"role": "user", "content": q}],
                                tokenize=False, add_generation_prompt=True)
    return p, p + str(g)


def find_span(text, sp):
    """Bir miktar metnini full text icinde bul (apostrof varyantlarina toleransli)."""
    p = text.find(sp)
    if p >= 0:
        return p
    s2 = sp
    for a, b in APOS.items():
        s2 = s2.replace(a, b)
    return text.find(s2)


def think_end_token(full, off, plen):
    """
    </think>'in son karakterine denk gelen token index'ini dondur (q_pos).
    Bulunamazsa (uretimde </think> yoksa) -> son gercek uretim tokeni, has_think=0.
    """
    p = full.find("</think>")
    if p >= 0:
        end = p + len("</think>")
        # </think>'i ortalayan/biten ve prompt SONRASINDA olan token
        cand = [i for i, (a, b) in enumerate(off)
                if not (a == 0 and b == 0) and a >= plen and a < end and b >= end]
        if cand:
            return cand[0], True
        cand = [i for i, (a, b) in enumerate(off)
                if not (a == 0 and b == 0) and a >= plen and b <= end]
        if cand:
            return cand[-1], True
    # fallback: son gercek uretim tokeni
    gen = [i for i, (a, b) in enumerate(off) if not (a == 0 and b == 0) and a >= plen]
    return (gen[-1] if gen else len(off) - 1), False


# --- RESUME ---
if os.path.exists(OUT):
    prev = pd.read_parquet(OUT)
    rows = prev.to_dict("records")
    done = set(int(x) for x in prev["idx"])
    print(">> devam:", len(done), "ornek zaten bitmis")
else:
    rows, done = [], set()
todo = tz[~tz["idx"].isin(done)]
print(">> yapilacak:", len(todo), "ornek")

t0 = time.time()
n_think = 0
for cnt, (_, r) in enumerate(todo.iterrows(), 1):
    temiz = json.loads(r["temiz_json"]) if isinstance(r["temiz_json"], str) else r["temiz_json"]
    prompt, full = build_full(r["soru"], r["uretim_metni"])
    plen_char = len(prompt)
    enc = tok(full, return_tensors="pt", return_offsets_mapping=True,
              truncation=True, max_length=MAXLEN)
    off = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to("cuda") for k, v in enc.items()}

    # SORGU = dusunmenin son tokeni (</think>)
    q_pos, has_think = think_end_token(full, off, plen_char)
    n_think += int(has_think)
    Q = [q_pos]

    # soru miktar span'leri -> token kolonlari
    def span_toks(sp):
        p = find_span(full, sp)
        if p < 0:
            return []
        s, e = p, p + len(sp)
        return [i for i, (ca, cb) in enumerate(off)
                if cb > s and ca < e and not (ca == 0 and cb == 0)]
    qspans = {m["metin"]: span_toks(m["metin"])
              for m in temiz.get("miktarlar", []) if m.get("metin")}
    qspans = {sp: t for sp, t in qspans.items() if t}
    allkeys = sorted({i for t in qspans.values() for i in t})

    score = torch.zeros(L, H, device="cuda")
    n_used = 0
    if allkeys and len(qspans) >= 2:
        kpos = {k: j for j, k in enumerate(allkeys)}
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        # G[l,h,q,key] = sorgu q'nun (=</think>) key tokenlarina dikkati
        G = torch.stack([out.attentions[l][0][:, Q, :][:, :, allkeys].float()
                         for l in range(L)])         # [42,16,1,|allkeys|]
        del out
        torch.cuda.empty_cache()
        # her miktar icin sorgu-bazli dikkat: sQ[span] = [42,16,1]
        sQ = {sp: G[:, :, :, [kpos[i] for i in t]].sum(-1) for sp, t in qspans.items()}
        spans = list(qspans.keys())
        for ed in temiz.get("kenarlar", []):
            A_sp, B_sp = ed.get("kaynak_metin"), ed.get("hedef_metin")
            if A_sp not in sQ or B_sp not in sQ:
                continue
            co_rel = (sQ[A_sp] * sQ[B_sp]).mean(-1)              # [42,16] iliskili
            others = [c for c in spans if c not in (A_sp, B_sp)]
            if others:
                ctrl = torch.stack([(sQ[A_sp] * sQ[c] + sQ[B_sp] * sQ[c]).mean(-1) / 2
                                    for c in others]).mean(0)    # iliskisiz kontrol
            else:
                ctrl = torch.zeros(L, H, device="cuda")
            score += (co_rel - ctrl)
            n_used += 1
        if n_used:
            score /= n_used
        del G, sQ
        torch.cuda.empty_cache()
    sc = score.cpu().numpy()

    rec = {"idx": int(r["idx"]), "etiket": int(r["etiket"]),
           "n_kenar": int(n_used), "q_pos": int(q_pos), "has_think": int(has_think)}
    for l in range(L):
        for h in range(H):
            rec[f"f_L{l}_H{h}"] = float(sc[l, h])
    rows.append(rec)

    if cnt % CHUNK == 0:
        pd.DataFrame(rows).to_parquet(OUT)
        print(f"  {len(rows)} ornek | {time.time()-t0:.0f} sn | "
              f"[HAS_THINK ORANI] {n_think/cnt:.2f}")

pd.DataFrame(rows).to_parquet(OUT)
df = pd.DataFrame(rows)
