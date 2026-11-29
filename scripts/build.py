#!/usr/bin/env python3
"""NEPSE Radar builder. Run by the GitHub workflow after the data repo changes.

1. reads every company CSV from the data repo (nothing is dropped: each symbol gets a status)
2. scores yesterday's saved forecasts against what really happened (the "journal")
3. updates the model: fine-tunes the saved checkpoint, or trains from scratch if none exists
4. writes site/data/*.json + site/model/* for the web page
"""
import os, sys, json, glob, math, time, copy, argparse
from pathlib import Path
import numpy as np, pandas as pd

WINDOW, NH = 60, 5
START_DATE = "2008-01-01"
MIN_ROWS_FOR_MODEL = WINDOW + 50            # 50 sessions of indicator warm-up + 60-session window
BIG_MOVE, VOL_MULT = 0.03, 1.5
MIN_AVG_TURNOVER, MIN_TRADE_DAYS = 2_000_000, 15
QS = (0.1, 0.5, 0.9)
NR, NC = 8, 4
HOLD_SESS, GAP = 30, NH + 1                 # most recent 30 sessions are the honest hold-out for accepting an update
FT_EPOCHS, FT_LR, FT_CAP, FT_YEARS, ACCEPT_TOL = 2, 3e-4, 120_000, 3, 0.002
SC_EPOCHS, SC_LR, SC_CAP, N_MODELS, BATCH = 12, 1.5e-3, 200_000, 3, 1024
JOURNAL_DAYS, SB_DAYS = 120, 500
SECTOR_URL = "https://shubhamnpk.github.io/yonepse/data/nepse_sector_wise_codes.json"
FEATS = ["ret", "hl", "oc", "vol_chg", "turn", "vol10", "vol20", "rsi", "sma5", "sma10", "sma20", "sma50", "macd",
         "mom5", "mom20", "dist_hi", "dist_lo", "mkt", "mkt5", "mkt20", "mktvol", "breadth", "rel", "sec_ret", "sec5", "sec_rel"]
REG_COLS = [f"y{h}" for h in range(1, NH + 1)] + ["hi1", "lo1", "vs1"]

def rj(path, default):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default

def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o

def wj(path, obj):
    Path(path).write_text(json.dumps(_clean(obj), separators=(",", ":"), allow_nan=False))

def set_output(**kw):
    p = os.environ.get("GITHUB_OUTPUT")
    if p:
        with open(p, "a") as f:
            for k, v in kw.items():
                f.write(f"{k}={v}\n")

def fnum(x, nd=4):
    x = float(x)
    return round(x, nd) if math.isfinite(x) else 0.0

# ------------------------------------------------------------------ data
NUM = ["open", "high", "low", "close", "traded_quantity", "traded_amount", "per_change"]

def load_stock(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["published_date"], errors="coerce")
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "close"]); df = df[df["close"] > 0]
    df = df.sort_values("date").drop_duplicates("date")
    df[["traded_quantity", "traded_amount"]] = df[["traded_quantity", "traded_amount"]].fillna(0)
    return df.reset_index(drop=True)

def stock_features(df):
    d = pd.DataFrame({"date": df["date"]})
    r = df["per_change"].copy()
    if r.abs().quantile(0.99) > 1.0:
        r = r / 100.0
    r = r.fillna(df["close"].pct_change()).fillna(0).clip(-0.15, 0.15)
    adj = (1 + r).cumprod(); lg = np.log(adj); cl = df["close"]
    d["px"], d["amt"], d["ret"] = cl, df["traded_amount"], r
    d["hl"] = ((df["high"] - df["low"]) / cl).clip(0, 0.3)
    d["oc"] = np.where(df["open"] > 0, cl / df["open"] - 1, 0).clip(-0.15, 0.15)
    lq, la = np.log1p(df["traded_quantity"]), np.log1p(df["traded_amount"])
    m20 = lq.rolling(20).mean()
    d["vol_chg"], d["turn"] = lq - m20, la - la.rolling(20).mean()
    d["vol10"], d["vol20"] = r.rolling(10).std(), r.rolling(20).std()
    delta = adj.diff()
    gain = delta.clip(lower=0).rolling(14).mean(); loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = (100 - 100 / (1 + gain / (loss + 1e-9))) / 100 - 0.5
    for k in (5, 10, 20, 50):
        d[f"sma{k}"] = adj / adj.rolling(k).mean() - 1
    d["macd"] = (adj.ewm(span=12).mean() - adj.ewm(span=26).mean()) / adj
    d["mom5"], d["mom20"] = adj / adj.shift(5) - 1, adj / adj.shift(20) - 1
    d["dist_hi"], d["dist_lo"] = adj / adj.rolling(50).max() - 1, adj / adj.rolling(50).min() - 1
    for h in range(1, NH + 1):
        d[f"y{h}"] = (lg.shift(-h) - lg).clip(-0.5, 0.5)
    o = df["open"].where(df["open"] > 0, cl); hh = df["high"].where(df["high"] > 0, cl); ll = df["low"].where(df["low"] > 0, cl)
    hi = pd.concat([hh, cl, o], axis=1).max(axis=1); lo = pd.concat([ll, cl, o], axis=1).min(axis=1)
    d["hi1"] = (np.log(hi / cl) + np.log1p(r)).shift(-1).clip(-0.3, 0.3)
    d["lo1"] = (np.log(lo / cl) + np.log1p(r)).shift(-1).clip(-0.3, 0.3)
    d["vs1"] = (lq.shift(-1) - m20).clip(-6, 6)
    return d

def load_sectors(local_file):
    m = {}
    try:
        import requests
        js = requests.get(SECTOR_URL, timeout=30).json()
        if isinstance(js, dict) and isinstance(js.get("data"), (dict, list)):
            js = js["data"]
        def add(sec, items):
            for it in items or []:
                s = it.get("symbol") if isinstance(it, dict) else it
                if isinstance(s, str):
                    m[s.strip().upper()] = str(sec)
        if isinstance(js, dict):
            for sec, items in js.items():
                if isinstance(items, list): add(sec, items)
        elif isinstance(js, list):
            for row in js:
                if isinstance(row, dict):
                    add(row.get("sector") or row.get("sectorName") or row.get("name"),
                        row.get("symbols") or row.get("scrips") or row.get("securities"))
    except Exception as e:
        print("sector download failed:", e)
    extra = rj(local_file, {})                      # optional hand-made {"SYMBOL": "Sector"} file in the repo
    m.update({k.upper(): v for k, v in extra.items()})
    return m

def prepare(files, sector_file):
    frames, raw = [], {}
    for f in files:
        sym = Path(f).stem.upper()
        try:
            df = load_stock(f)
        except Exception as e:
            print("skipping", sym, e); continue
        if len(df) == 0:
            continue
        tail = df.tail(60)
        raw[sym] = {"rows": int(len(df)), "last": str(df["date"].iloc[-1].date()), "first": str(df["date"].iloc[0].date()),
                    "c": float(df["close"].iloc[-1]), "h": [round(float(v), 1) for v in tail["close"]],
                    "hd": [str(v.date()) for v in tail["date"]],
                    "chg": float(df["per_change"].iloc[-1]) if np.isfinite(df["per_change"].iloc[-1]) else 0.0}
        if len(df) >= 3:
            d = stock_features(df); d["sym"] = sym; frames.append(d)
    big = pd.concat(frames, ignore_index=True)
    mkt = big.groupby("date")["ret"].mean().sort_index()
    breadth = (big["ret"] > 0).groupby(big["date"]).mean().sort_index()
    big["mkt"] = big["date"].map(mkt); big["mkt5"] = big["date"].map(mkt.rolling(5).mean())
    big["mkt20"] = big["date"].map(mkt.rolling(20).mean()); big["mktvol"] = big["date"].map(mkt.rolling(10).std())
    big["breadth"] = big["date"].map(breadth); big["rel"] = big["ret"] - big["mkt"]
    smap = load_sectors(sector_file)
    big["sector"] = big["sym"].map(smap).fillna("UNK")
    sp = big.pivot_table(index="date", columns="sector", values="ret", aggfunc="mean").sort_index()
    sec = pd.concat([sp.stack().rename("sec_ret"), sp.rolling(5, min_periods=5).mean().stack().rename("sec5")], axis=1).reset_index()
    big = big.merge(sec, on=["date", "sector"], how="left")
    big["sec_rel"] = big["ret"] - big["sec_ret"]
    big = big[big["date"] >= START_DATE]
    return big, raw, smap

# ------------------------------------------------------------------ journal / scoreboard
def score_journal(journal, big, base_rate, sb):
    """Compare saved forecasts with what happened the next session. Mutates journal rows (adds outcome) and sb."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    dates = [d for d in journal if d not in set(sb["scored"])]
    if not dates:
        return
    sub = big[big["date"].isin(pd.to_datetime(dates))].dropna(subset=["y1"])
    out = {(r.sym, str(r.date.date())): r.y1 for r in sub[["sym", "date", "y1"]].itertuples()}
    for d in sorted(dates):
        rows = journal[d]; keep = [r for r in rows if (r[0], d) in out]
        if len(keep) < 30:
            continue
        y = np.array([out[(r[0], d)] for r in keep]); up = (y > 0).astype(int)
        P = np.array([r[1] for r in keep]); lean = np.array([r[7] for r in keep]); liq = np.array([r[8] for r in keep]) == 1
        r10 = np.array([r[5] for r in keep]); r90 = np.array([r[6] for r in keep])
        for r, yy in zip(keep, y):
            r[9:] = [1 if yy > 0 else 0, round(float(np.expm1(yy)) * 100, 2)]
        def auc(m):
            return float(roc_auc_score(up[m], P[m])) if m.sum() >= 20 and 0 < up[m].sum() < m.sum() else None
        def ic(m):
            return float(spearmanr(P[m], y[m])[0]) if m.sum() >= 20 else None
        lm = liq & (lean != 0)
        hit = float(((lean[lm] == 1) & (y[lm] > 0)).sum() + ((lean[lm] == -1) & (y[lm] < 0)).sum()) / lm.sum() if lm.sum() else None
        order = np.argsort(P[liq]); q = max(1, liq.sum() // 5)
        ysl = np.expm1(y[liq]) * 100
        day = {"d": d, "n": int(len(keep)), "nl": int(liq.sum()), "auc": auc(np.ones(len(keep), bool)), "ic": ic(np.ones(len(keep), bool)),
               "aucl": auc(liq), "icl": ic(liq), "hit": hit, "hitn": int(lm.sum()), "cov": float(((y >= r10) & (y <= r90)).mean()),
               "top": float(ysl[order[-q:]].mean()) if liq.sum() >= 10 else None, "bot": float(ysl[order[:q]].mean()) if liq.sum() >= 10 else None,
               "all": float(ysl.mean()) if liq.sum() else None}
        sb["days"].append(day); sb["scored"].append(d)
        bins = np.minimum((P * 10).astype(int), 9)
        for b, u in zip(bins, up):
            sb["cal"]["n"][b] += 1; sb["cal"]["up"][b] += int(u)
        wrong = [(abs(float(np.expm1(y[j])) * 100), j) for j, r in enumerate(keep) if lean[j] != 0 and liq[j] and ((lean[j] == 1) != (y[j] > 0))]
        for mag, j in sorted(wrong, key=lambda t: -t[0])[:5]:
            sb["misses"].append({"d": d, "s": keep[j][0], "p": keep[j][1], "lean": int(lean[j]), "act": round(float(np.expm1(y[j])) * 100, 2)})
    sb["days"] = sorted(sb["days"], key=lambda x: x["d"])[-SB_DAYS:]
    sb["scored"] = sorted(sb["scored"])[-SB_DAYS:]
    sb["misses"] = sorted(sb["misses"], key=lambda x: x["d"])[-40:]

def sb_summary(sb):
    def avg(key, n):
        v = [d[key] for d in sb["days"][-n:] if d.get(key) is not None]
        return (float(np.mean(v)), len(v)) if v else (None, 0)
    out = {}
    for n, tag in ((20, "last20"), (60, "last60"), (10_000, "all")):
        out[tag] = {k: avg(k, n)[0] for k in ("aucl", "icl", "hit", "cov", "top", "bot", "all")}
        out[tag]["sessions"] = len(sb["days"][-n:])
    return out

# ------------------------------------------------------------------ model (PyTorch, imported lazily)
def torch_engine():
    import torch, torch.nn as nn, torch.nn.functional as Fn

    class StockNet(nn.Module):
        def __init__(s, n_feat, n_stocks, n_sec, W=WINDOW, d=80, heads=4, layers=2, emb=8, drop=0.15):
            super().__init__()
            s.emb, s.semb = nn.Embedding(n_stocks, emb), nn.Embedding(n_sec, 4)
            s.inp = nn.Linear(n_feat, d)
            s.conv = nn.Conv1d(d, d, 5, padding=2)
            s.pos = nn.Parameter(torch.randn(1, W, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, activation="gelu", batch_first=True, norm_first=True)
            s.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            s.gru = nn.GRU(d, d, batch_first=True)
            s.pool = nn.Linear(d, 1); s.norm = nn.LayerNorm(d)
            s.mlp = nn.Sequential(nn.Linear(2 * d + emb + 4, 160), nn.GELU(), nn.Dropout(drop))
            s.cls = nn.Linear(160, NC)
            s.med, s.dlo, s.dhi = nn.Linear(160, NR), nn.Linear(160, NR), nn.Linear(160, NR)
        def forward(s, x, sid, sec):
            h = s.inp(x)
            h = h + s.conv(h.transpose(1, 2)).transpose(1, 2) + s.pos
            h = s.norm(s.tf(h))
            g, _ = s.gru(h)
            w = torch.softmax(s.pool(h), 1)
            z = s.mlp(torch.cat([g[:, -1], (w * h).sum(1), s.emb(sid), s.semb(sec)], 1))
            med = s.med(z)
            lo, hi = med - Fn.softplus(s.dlo(z)), med + Fn.softplus(s.dhi(z))
            return s.cls(z), torch.stack([lo, med, hi], -1)

    class Engine:
        def __init__(self, ctx):
            torch.set_num_threads(max(1, os.cpu_count() or 1))
            self.c = ctx
            self.Ft = torch.tensor(ctx["F"]); self.Yt = torch.tensor(np.nan_to_num(ctx["Y"] / ctx["ysd"]), dtype=torch.float32)
            self.sid, self.sec = torch.tensor(ctx["sid_row"]), torch.tensor(ctx["sec_row"])
            self.Ct, self.CMt = torch.tensor(ctx["C"]), torch.tensor(ctx["CM"])
            self.offs = torch.arange(-WINDOW + 1, 1); self.qs = torch.tensor(QS)
        def new_model(self):
            return StockNet(len(FEATS), len(self.c["syms"]), len(self.c["secs"]))
        def from_state(self, state):
            m = self.new_model(); sd = m.state_dict()
            for k, v in state.items():                      # new stocks / sectors get the average embedding
                if k in ("emb.weight", "semb.weight") and v.shape[0] < sd[k].shape[0]:
                    new = sd[k].clone(); new[:v.shape[0]] = v; new[v.shape[0]:] = v.mean(0); sd[k] = new
                else:
                    sd[k] = v
            m.load_state_dict(sd); return m
        def batch_loss(self, model, b):
            x = self.Ft[b[:, None] + self.offs]
            lc, q = model(x, self.sid[b], self.sec[b])
            cm = self.CMt[b]
            l_cls = (Fn.binary_cross_entropy_with_logits(lc, self.Ct[b], reduction="none") * cm).sum() / cm.sum().clamp(min=1)
            e = self.Yt[b].unsqueeze(-1) - q
            return l_cls + torch.maximum(self.qs * e, (self.qs - 1) * e).mean()
        @torch.no_grad()
        def loss_on(self, model, idx, bs=2048):
            model.eval(); tot = 0.0
            for i in range(0, len(idx), bs):
                b = torch.tensor(idx[i:i + bs]); tot += self.batch_loss(model, b).item() * len(b)
            return tot / max(1, len(idx))
        @torch.no_grad()
        def predict(self, model, idx, bs=2048):
            model.eval(); lo, qq = [], []
            for i in range(0, len(idx), bs):
                b = torch.tensor(idx[i:i + bs]); a, q = model(self.Ft[b[:, None] + self.offs], self.sid[b], self.sec[b])
                lo.append(a); qq.append(q)
            return torch.cat(lo).numpy(), torch.cat(qq).numpy()
        def train(self, model, idx, epochs, lr, deadline, cap, seed, val_idx=None, onecycle=False, boost=None, tag=""):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            per_ep = min(cap, len(idx)) + (len(boost) if boost is not None else 0)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(per_ep / BATCH) + 1) if onecycle else None
            best, best_state = float("inf"), None
            for ep in range(epochs):
                sub = rng.permutation(idx)[:cap]
                if boost is not None:
                    sub = rng.permutation(np.concatenate([sub, boost]))
                model.train(); tot = 0.0; n = 0
                for i in range(0, len(sub), BATCH):
                    if time.time() > deadline:
                        break
                    b = torch.tensor(sub[i:i + BATCH]); loss = self.batch_loss(model, b)
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                    if sched: sched.step()
                    tot += loss.item() * len(b); n += len(b)
                if val_idx is not None and n:
                    v = self.loss_on(model, val_idx)
                    print(f"  {tag} epoch {ep+1}: train loss {tot/max(n,1):.4f}  holdout loss {v:.4f}", flush=True)
                    if v < best: best, best_state = v, copy.deepcopy(model.state_dict())
                if time.time() > deadline:
                    print("  time budget reached"); break
            if best_state is not None:
                model.load_state_dict(best_state)
            return best
    return torch, Engine

# ------------------------------------------------------------------ forecast fields
def make_forecast(c, p, Q, ysd, base_rate):
    Qr = Q * ysd[:, None]
    clip = lambda v: float(min(max(v, c * 0.85), c * 1.15))
    P = lambda k, j, d1=False: (clip(c * math.exp(Qr[k, j])) if d1 else float(c * math.exp(Qr[k, j])))
    close1, high1, low1 = P(0, 1, True), P(5, 1, True), P(6, 1, True)
    exp_high, exp_low = max(high1, close1), min(low1, close1)
    path = [[P(d, 0, d == 0), P(d, 1, d == 0), P(d, 2, d == 0)] for d in range(NH)]
    mid5 = path[4][1] / c - 1; rng_pct = (exp_high - exp_low) / c * 100
    pu, p3u, p3d, pv = (float(x) for x in p)
    b0 = base_rate[0]
    lean = 1 if (pu >= b0 + .07 and mid5 > 0) else -1 if (pu <= b0 - .07 and mid5 < 0) else 0
    flags = []
    if p3u >= max(2 * base_rate[1], 0.08): flags.append("big-up chance high")
    if p3d >= max(2 * base_rate[2], 0.08): flags.append("big-drop chance high")
    if rng_pct >= 5: flags.append("wide day range")
    if pv >= 1.5 * base_rate[3]: flags.append("volume pick-up likely")
    return {"p": [fnum(pu), fnum(p3u), fnum(p3d), fnum(pv)], "lo": round(exp_low, 1), "hi": round(exp_high, 1), "cl": round(close1, 1),
            "cll": round(clip(c * math.exp(Qr[0, 0])), 1), "clh": round(clip(c * math.exp(Qr[0, 2])), 1),
            "path": [[round(v, 1) for v in r] for r in path], "volx": fnum(math.exp(Qr[7, 1]), 2), "lean": lean, "flags": flags,
            "r10": fnum(math.log(max(clip(c * math.exp(Qr[0, 0])), 1e-9) / c), 5), "r90": fnum(math.log(max(clip(c * math.exp(Qr[0, 2])), 1e-9) / c), 5)}

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--site", required=True)
    ap.add_argument("--mode", default="auto", choices=["auto", "incremental", "full"])
    ap.add_argument("--force", action="store_true"); ap.add_argument("--fake-model", action="store_true", help="smoke test without PyTorch")
    ap.add_argument("--max-minutes", type=float, default=300); ap.add_argument("--seed-ckpt", default="seed/nepse_v3.pt")
    ap.add_argument("--data-sha", default=""); ap.add_argument("--data-commit-date", default="")
    ap.add_argument("--sector-file", default="sectors.json")
    a = ap.parse_args()
    t0 = time.time(); deadline = t0 + a.max_minutes * 60 - 600
    site = Path(a.site); (site / "data").mkdir(parents=True, exist_ok=True); (site / "model").mkdir(parents=True, exist_ok=True)
    state = rj(site / "data/state.json", {})
    files = sorted(glob.glob(os.path.join(a.data_dir, "*.csv")))
    if not files:
        sys.exit("no CSV files in " + a.data_dir)
    big, raw, smap = prepare(files, a.sector_file)
    asof = max(pd.Timestamp(v["last"]) for v in raw.values()); asof_s = str(asof.date())
    print(f"{len(raw)} symbols in the data repo, latest trading date {asof_s}")
    if state.get("asof") == asof_s and not a.force and a.mode != "full":
        print("no new trading session since the last run: nothing to do"); set_output(updated="false"); return

    # ---- scoreboard: grade earlier forecasts
    journal = rj(site / "data/journal.json", {})
    sb = rj(site / "data/scoreboard.json", {})
    sb.setdefault("days", []); sb.setdefault("scored", []); sb.setdefault("misses", [])
    sb.setdefault("cal", {"n": [0] * 10, "up": [0] * 10})
    base_rate = state.get("base_rate", [0.45, 0.07, 0.05, 0.28])
    score_journal(journal, big, base_rate, sb)

    # ---- model
    ckpt_path, seed_path = site / "model/nepse_ckpt.pt", Path(a.seed_ckpt)
    ck, torch = None, None
    if not a.fake_model:
        import torch as _t; torch = _t
        for p in (ckpt_path, seed_path):
            if p.exists():
                ck = torch.load(p, map_location="cpu", weights_only=False); print("loaded checkpoint", p); break
    mode = "fake" if a.fake_model else (a.mode if a.mode != "auto" else ("incremental" if ck else "full"))
    if mode == "incremental" and ck is None:
        mode = "full"
    if ck is not None and list(ck.get("feats", [])) != FEATS:
        print("checkpoint features differ: training from scratch"); ck, mode = None, ("fake" if a.fake_model else "full")
    syms = list(ck["syms"]) if ck else []
    syms += sorted(set(big["sym"]) - set(syms))
    secs = list(ck["secs"]) if ck else []
    secs += sorted((set(big["sector"]) | {"UNK"}) - set(secs))
    sym2id, sec2id = {s: i for i, s in enumerate(syms)}, {s: i for i, s in enumerate(secs)}

    big = big.sort_values(["sym", "date"]).dropna(subset=FEATS).reset_index(drop=True)
    pos = big.groupby("sym").cumcount().to_numpy(); valid_end = pos >= WINDOW - 1
    F = big[FEATS].to_numpy(np.float32); Y = big[REG_COLS].to_numpy(np.float32)
    sid_row = big["sym"].map(sym2id).to_numpy(np.int64); sec_row = big["sector"].map(sec2id).to_numpy(np.int64)
    date_row = big["date"].to_numpy(); px_row = big["px"].to_numpy(np.float32)
    C = np.stack([Y[:, 0] > 0, Y[:, 0] > BIG_MOVE, Y[:, 0] < -BIG_MOVE, Y[:, 7] > np.log(VOL_MULT)], 1).astype(np.float32)
    CM = np.ones_like(C); CM[:, 0] = np.abs(np.nan_to_num(Y[:, 0])) > 1e-9
    idx_all = np.where(valid_end & np.isfinite(Y).all(1))[0]
    ud = np.sort(np.unique(date_row[idx_all])); dt_all = date_row[idx_all]
    hold_start = ud[-HOLD_SESS]; train_end = ud[-HOLD_SESS - GAP]
    val_idx = idx_all[dt_all >= hold_start]
    tr_idx = idx_all[dt_all <= train_end]
    if mode == "incremental":
        tr_idx = tr_idx[date_row[tr_idx] >= (np.datetime64(asof_s) - np.timedelta64(365 * FT_YEARS, "D"))]
    print(f"mode {mode}: {len(tr_idx)} training samples, {len(val_idx)} hold-out samples")

    if ck is not None and mode == "incremental":
        mu, sd, ysd = (np.array(ck[k], np.float32) for k in ("mu", "sd", "ysd"))
    else:
        trm = date_row <= train_end
        mu, sd = F[trm].mean(0), F[trm].std(0) + 1e-8
        ysd = Y[tr_idx].std(0) if len(tr_idx) else np.ones(NR, np.float32)
    F = np.clip((F - mu) / sd, -5, 5).astype(np.float32)
    if len(tr_idx):
        base_rate = [float(C[tr_idx, 0][CM[tr_idx, 0] > 0].mean()), float(C[tr_idx, 1].mean()), float(C[tr_idx, 2].mean()), float(C[tr_idx, 3].mean())]

    # last window of every stock
    last_rows = big.groupby("sym").tail(1).index.to_numpy()
    fresh = date_row[last_rows] >= (np.datetime64(asof_s) - np.timedelta64(10, "D"))
    last_rows = last_rows[valid_end[last_rows] & fresh]

    history_entry = {"date": asof_s, "mode": mode, "samples": int(len(tr_idx)), "accepted": None, "before": None, "after": None}
    models, params = [], 0
    if mode != "fake":
        ctx = dict(F=F, Y=Y, C=C, CM=CM, sid_row=sid_row, sec_row=sec_row, syms=syms, secs=secs, ysd=ysd)
        torch, Engine = torch_engine(); eng = Engine(ctx)
        recent = tr_idx[date_row[tr_idx] >= np.datetime64(asof_s) - np.timedelta64(60, "D")]
        if mode == "incremental":
            states = ck["states"]; accepted = 0; bs, as_ = [], []
            for i, st in enumerate(states):
                old = eng.from_state(st); before = eng.loss_on(old, val_idx)
                new = eng.from_state(st)
                eng.train(new, tr_idx, FT_EPOCHS, FT_LR, deadline, FT_CAP, 100 + i, val_idx=None, boost=np.repeat(recent, 2) if len(recent) else None, tag=f"model {i+1}")
                after = eng.loss_on(new, val_idx); ok = after <= before * (1 + ACCEPT_TOL)
                print(f"  model {i+1}: hold-out loss {before:.4f} -> {after:.4f}: {'ACCEPTED' if ok else 'rejected, keeping the old weights'}")
                models.append(new if ok else old); accepted += int(ok); bs.append(before); as_.append(after)
            history_entry.update(accepted=f"{accepted}/{len(states)}", before=round(float(np.mean(bs)), 4), after=round(float(np.mean(as_)), 4))
        else:
            budget = max(300.0, deadline - time.time())
            for i in range(N_MODELS):
                m = eng.new_model(); end = time.time() + budget / (N_MODELS - i)
                v = eng.train(m, tr_idx, SC_EPOCHS, SC_LR, end, SC_CAP, 1 + i, val_idx=val_idx, onecycle=True, tag=f"model {i+1}")
                models.append(m); history_entry.update(accepted=f"{N_MODELS}/{N_MODELS}", after=round(float(v), 4) if math.isfinite(v) else None)
        params = sum(p.numel() for p in models[0].parameters())
        for m in models:
            m.eval()
    print(f"model step done in {(time.time()-t0)/60:.1f} min")

    # ---- predictions for the next session
    N = len(last_rows)
    if mode == "fake":
        rng = np.random.default_rng(int(asof.strftime("%Y%m%d")))
        p_all = np.clip(rng.normal([0.45, 0.07, 0.05, 0.28], [0.12, 0.04, 0.03, 0.12], (N, 4)), 0.01, 0.95)
        med = rng.normal(0, 0.4, (N, NR, 1)); wd = np.abs(rng.normal(0.5, 0.1, (N, NR, 1)))
        Qf = np.concatenate([med - wd, med, med + wd], 2).astype(np.float32)
        Qf[:, 5], Qf[:, 6] = [0.3, 0.6, 0.9], [-0.9, -0.6, -0.3]
    else:
        outs = [eng.predict(m, last_rows) for m in models]
        p_all = np.mean([1 / (1 + np.exp(-o[0])) for o in outs], 0); Qf = np.mean([o[1] for o in outs], 0)

    # liquidity from the last 20 market sessions
    cal_dates = np.sort(big["date"].unique())[-20:]
    sub = big[big["date"].isin(cal_dates)]
    days_traded = sub.groupby("sym").size(); avg_amt = sub.groupby("sym")["amt"].sum() / 20
    fc_by_sym = {}
    for i, r in enumerate(last_rows):
        s = big["sym"].iat[r]; c = float(px_row[r])
        fc_by_sym[s] = make_forecast(c, p_all[i], Qf[i], ysd, base_rate)

    # ---- journal (today's forecasts, graded tomorrow)
    liq_of = lambda s: bool(days_traded.get(s, 0) >= MIN_TRADE_DAYS and avg_amt.get(s, 0) >= MIN_AVG_TURNOVER)
    journal[asof_s] = [[s, f["p"][0], f["p"][1], f["p"][2], f["p"][3], f["r10"], f["r90"], f["lean"], int(liq_of(s))] for s, f in fc_by_sym.items()]
    for d in sorted(journal)[:-JOURNAL_DAYS]:
        del journal[d]
    trk = {}
    for d in sorted(journal):
        for r in journal[d]:
            if len(r) >= 11:
                trk.setdefault(r[0], []).append([d, r[1], r[9]])

    # ---- site json
    ns = asof + pd.Timedelta(days=1)
    while ns.weekday() in (4, 5):
        ns += pd.Timedelta(days=1)
    stocks, counts = [], {"ok": 0, "thin": 0, "stale": 0, "new": 0}
    for s in sorted(raw):
        v = raw[s]; last = pd.Timestamp(v["last"]); liq = liq_of(s)
        sec = smap.get(s, "UNK")
        base_ = {"s": s, "sec": sec, "c": v["c"], "last": v["last"], "rows": v["rows"], "liq": liq, "amt": round(float(avg_amt.get(s, 0)) / 1e6, 2),
                 "chg": round(v["chg"], 2), "h": v["h"], "hd": v["hd"]}
        if s in fc_by_sym:
            st, note = ("ok", "") if liq else ("thin", "Trades rarely: treat the numbers with great caution.")
            base_.update(fc_by_sym[s]); base_.pop("r10"); base_.pop("r90")
            base_["trk"] = trk.get(s, [])[-12:]
        elif (asof - last).days > 10:
            st, note = "stale", f"No trade since {v['last']} ({(asof - last).days} days ago), so there is no forecast."
        else:
            need = max(0, MIN_ROWS_FOR_MODEL - v["rows"])
            st, note = "new", (f"Only {v['rows']} trading sessions so far. Forecasts start after about {need} more." if need else "Not enough clean recent history for a forecast.")
        base_["st"], base_["note"] = st, note; counts[st] += 1
        stocks.append(base_)
    liq_f = [x for x in stocks if x["st"] == "ok"]
    version_n = state.get("version_n", 0) + 1 if state.get("asof") == asof_s else 1
    hist = (state.get("history", []) + [history_entry])[-30:]
    meta = {"asof": asof_s, "next_session": str(ns.date()), "generated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data_commit": {"sha": a.data_sha, "date": a.data_commit_date}, "base_rate": [fnum(x) for x in base_rate],
            "model": {"version": f"{asof_s}.{version_n}", "mode": mode, "params": int(params) or state.get("params", 0), "n_models": len(models) or state.get("n_models", 0),
                      "data_from": START_DATE, "window": WINDOW, "fake": mode == "fake"},
            "counts": {**counts, "repo": len(raw)}, "history": hist,
            "market": {"avg_pup": fnum(np.mean([x["p"][0] for x in liq_f]) if liq_f else 0),
                       "up_today": fnum(np.mean([x["chg"] > 0 for x in liq_f]) if liq_f else 0),
                       "lean_up": int(sum(x["lean"] == 1 for x in liq_f)), "lean_down": int(sum(x["lean"] == -1 for x in liq_f))}}
    wj(site / "data/predictions.json", {"meta": meta, "stocks": stocks})
    wj(site / "data/scoreboard.json", {**sb, "summary": sb_summary(sb), "asof": asof_s})
    wj(site / "data/journal.json", journal)
    wj(site / "data/state.json", {"asof": asof_s, "data_sha": a.data_sha, "data_commit_date": a.data_commit_date, "version_n": version_n,
                                    "base_rate": base_rate, "history": hist, "params": meta["model"]["params"], "n_models": meta["model"]["n_models"]})
    if mode != "fake":
        torch.save({"states": [m.state_dict() for m in models], "mu": mu.tolist(), "sd": sd.tolist(), "ysd": ysd.tolist(), "syms": syms, "secs": secs,
                    "feats": FEATS, "asof": asof_s}, ckpt_path)
        wj(site / "model/model_card.json", {"version": meta["model"]["version"], "asof": asof_s, "params_per_model": meta["model"]["params"],
                                              "n_models": len(models), "features": FEATS, "window": WINDOW, "outputs": ["p_up", "p_up_3pct", "p_down_3pct", "p_volume_surge", "close_d1..d5 (10/50/90)", "high_d1", "low_d1", "volume_d1"],
                                              "training_history": hist})
    print(f"wrote forecasts for {counts['ok'] + counts['thin']} stocks ({counts}); done in {(time.time()-t0)/60:.1f} min")
    set_output(updated="true", asof=asof_s, version=meta["model"]["version"], scored=len(sb["days"]))
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        s = sb_summary(sb)["last60"]
        with open(summ, "a") as f:
            f.write(f"### NEPSE Radar updated\n- data up to **{asof_s}**, model `{meta['model']['version']}` ({mode})\n- stocks: {counts}\n"
                    f"- update check: {history_entry['accepted']} models accepted (hold-out loss {history_entry['before']} -> {history_entry['after']})\n"
                    f"- live scoreboard (last 60 sessions, liquid): AUC {s['aucl']}, rank-IC {s['icl']}\n")

if __name__ == "__main__":
    main()
