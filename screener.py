"""
Daily NSE Large/Mid-cap screener: OI build-up + price-action (stocks that have NOT moved yet but are set up to).
Universe : Nifty 100 (large) + Nifty Midcap 100, restricted to F&O stocks (so OI exists).
OI data  : NSE F&O bhavcopy (futures OI, all expiries summed so rollover doesn't distort)
Price    : Yahoo Finance daily candles (SYMBOL.NS)
Output   : printed + Telegram and/or Email (set via environment variables)
Not investment advice. Use your own stop-loss and position sizing.
"""
import io, os, zipfile, smtplib, datetime as dt
from email.mime.text import MIMEText
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, requests, yfinance as yf

S = requests.Session()
S.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
})
TOP_N = int(os.getenv("TOP_N", 10))


# ---------------- universe ----------------
def get_universe():
    base = "https://nsearchives.nseindia.com/content/indices/"
    out = {}
    for tag, f in [("Large", "ind_nifty100list.csv"), ("Mid", "ind_niftymidcap100list.csv")]:
        r = S.get(base + f, timeout=30)
        r.raise_for_status()
        for s in pd.read_csv(io.StringIO(r.text))["Symbol"]:
            out.setdefault(s.strip(), tag)
    return out


# ---------------- OI (F&O bhavcopy) ----------------
def fo_bhav(d):
    url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    try:
        r = S.get(url, timeout=40)
        if r.status_code != 200:
            return None
        z = zipfile.ZipFile(io.BytesIO(r.content))
        df = pd.read_csv(z.open(z.namelist()[0]))
    except Exception:
        return None
    df = df[df["FinInstrmTp"] == "STF"]
    return df.groupby("TckrSymb")["OpnIntrst"].sum()


def get_oi_history(today, want=6):
    frames, d = {}, today
    for _ in range(25):
        if d.weekday() < 5:
            s = fo_bhav(d)
            if s is not None:
                frames[d] = s
        if len(frames) >= want:
            break
        d -= dt.timedelta(days=1)
    if len(frames) < 2:
        return None
    df = pd.DataFrame(frames).sort_index(axis=1)  # oldest -> newest
    return df


# ---------------- indicators ----------------
def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n).mean()
    return 100 - 100 / (1 + up / dn)


def analyze(sym, df, oi_row):
    df = df.dropna()
    if len(df) < 210:
        return None
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    px = c.iloc[-1]
    sma50, sma200 = c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
    bw = 4 * c.rolling(20).std() / c.rolling(20).mean()
    bw_pct = (bw.iloc[-120:] <= bw.iloc[-1]).mean() * 100          # low = squeeze
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]
    ret1, ret5, ret20 = px / c.iloc[-2] - 1, px / c.iloc[-6] - 1, px / c.iloc[-21] - 1
    dist_hi = px / h.iloc[-21:-1].max() - 1                         # distance to prior 20d high
    volr = v.iloc[-1] / v.iloc[-21:-1].mean()
    r = rsi(c).iloc[-1]
    nr7 = (h - l).iloc[-1] <= (h - l).iloc[-7:].min()

    oi1 = oi5 = np.nan
    if oi_row is not None:
        o = oi_row.dropna()
        if len(o) >= 2 and o.iloc[-2] > 0:
            oi1 = o.iloc[-1] / o.iloc[-2] - 1
            oi5 = o.iloc[-1] / o.iloc[0] - 1

    # ---- hard filters: skip stocks that already ran / are broken ----
    if ret20 > 0.15 or ret5 > 0.06 or r > 75 or px < sma200:
        return None

    score, why = 0, []
    if px > sma50 > sma200:
        score += 3; why.append("uptrend (>50&200DMA)")
    elif px > sma200:
        score += 1
    if bw_pct <= 20:
        score += 2; why.append("tight squeeze")
    elif bw_pct <= 35:
        score += 1; why.append("compressing")
    if nr7:
        score += 1; why.append("NR7")
    if -0.03 <= dist_hi <= 0.005:
        score += 2; why.append("at 20d-high breakout zone")
    elif -0.05 <= dist_hi < -0.03:
        score += 1
    if abs(ret5) < 0.03:
        score += 1; why.append("not moved (5d<3%)")
    if 50 <= r <= 68:
        score += 1
    if volr > 1.3 and ret1 > 0:
        score += 1; why.append("volume pickup")

    tag = "NA"
    if not np.isnan(oi1):
        if ret1 > 0 and oi1 > 0.01:
            score += 2; tag = "Long buildup"
        elif ret1 > 0 and oi1 < -0.01:
            score += 1; tag = "Short covering"
        elif ret1 < 0 and oi1 > 0.01:
            score -= 3; tag = "Short buildup"
        elif ret1 < 0 and oi1 < -0.01:
            score -= 2; tag = "Long unwinding"
        else:
            tag = "Neutral"
        if oi5 > 0.05 and ret5 < 0.04:
            score += 2; why.append(f"OI +{oi5*100:.0f}% in 5d w/o price move (accumulation)")
    else:
        return None

    entry = float(h.iloc[-1]) * 1.001
    sl = max(float(l.iloc[-5:].min()), entry - 2 * atr)
    tgt = entry + 2 * (entry - sl)
    return dict(Symbol=sym, Score=score, Close=round(px, 1), Chg1d=round(ret1 * 100, 1),
                Ret5d=round(ret5 * 100, 1), OI1d=round(oi1 * 100, 1), OI5d=round(oi5 * 100, 1),
                OI=tag, RSI=round(r, 0), Entry=round(entry, 1), SL=round(sl, 1), Tgt=round(tgt, 1),
                Why="; ".join(why))


# ---------------- delivery ----------------
def send_telegram(text):
    tok, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
    if tok and chat:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      data={"chat_id": chat, "text": text[:4000]}, timeout=30)


def send_email(subject, text):
    u, p, to = os.getenv("EMAIL_USER"), os.getenv("EMAIL_APP_PASSWORD"), os.getenv("EMAIL_TO")
    if u and p and to:
        m = MIMEText(text)
        m["Subject"], m["From"], m["To"] = subject, u, to
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
            s.login(u, p)
            s.send_message(m)


def main():
    today = dt.datetime.now(ZoneInfo("Asia/Kolkata")).date()
    uni = get_universe()
    oi = get_oi_history(today)
    if oi is None:
        msg = "Screener: could not fetch NSE F&O bhavcopy today (not published yet / NSE blocked). Try later."
        print(msg); send_telegram(msg); return
    fno = [s for s in uni if s in oi.index]
    print(f"{len(fno)} F&O large/mid stocks, OI days: {[d.strftime('%d-%b') for d in oi.columns]}")

    data = yf.download([s + ".NS" for s in fno], period="1y", group_by="ticker",
                       auto_adjust=True, threads=True, progress=False)
    rows = []
    for s in fno:
        try:
            res = analyze(s, data[s + ".NS"], oi.loc[s])
            if res:
                res["Cap"] = uni[s]
                rows.append(res)
        except Exception:
            continue
    if not rows:
        print("No candidates today."); return
    df = pd.DataFrame(rows).sort_values("Score", ascending=False).head(TOP_N)

    lines = [f"NSE Large/Mid-cap setups for next session ({today:%d-%b-%Y})", ""]
    for i, r in enumerate(df.itertuples(), 1):
        lines.append(f"{i}. {r.Symbol} [{r.Cap}] score {r.Score} | CMP {r.Close} ({r.Chg1d:+}%) | "
                     f"OI {r.OI} ({r.OI1d:+}% 1d, {r.OI5d:+}% 5d)\n"
                     f"   Buy above {r.Entry} | SL {r.SL} | Tgt {r.Tgt} | {r.Why}")
    lines += ["", "Levels are mechanical (prior-day high / 5d low / 2R). Not investment advice."]
    text = "\n".join(lines)
    print(text)
    send_telegram(text)
    send_email(f"NSE daily picks {today:%d-%b}", text)


if __name__ == "__main__":
    main()
