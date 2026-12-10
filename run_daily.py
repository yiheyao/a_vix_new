"""
每个交易日收盘后运行：
1. 从新浪财经抓取中证1000股指期权（mo）、沪深300股指期权（io）近月、次月的完整报价
2. 按 Cboe VIX 方法计算 30 天隐含波动率指数（见 vix_calc.py）
3. 从期权论坛下载 QVIX 各版本，用于核对和历史分位
4. 结果写入 data/ 目录（同一天重复运行会覆盖当天那一行）
"""

import calendar
import datetime as dt
import json
import math
import os
import sys
import traceback

import pandas as pd
import requests

from vix_calc import term_variance, vix_from_terms

RISK_FREE = 0.015          # 无风险利率近似（中国1年期国债收益率约1.3%-1.5%），对结果影响很小
ROLL_DAYS = 7              # 与原上交所 iVIX 一致：近月剩余不足7天就换到下一个月
BJ = dt.timezone(dt.timedelta(hours=8))
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Referer": "https://stock.finance.sina.com.cn/",
}

QVIX_COLS = {  # 期权论坛 k.csv 中各版本 QVIX 收盘价所在列（与 AKShare 一致）
    "qvix_50etf": 4, "qvix_300etf": 12, "qvix_500etf": 70, "qvix_cyb": 74,
    "qvix_100etf": 78, "qvix_kcb": 86,
    # 论坛自己的沪深300指数(20)、中证1000指数(28)两列目前是 #NAME? 错误值，暂不使用
}


def third_friday(year: int, month: int) -> dt.date:
    c = calendar.Calendar(firstweekday=calendar.MONDAY)
    fridays = [d for d in c.itermonthdates(year, month) if d.weekday() == 4 and d.month == month]
    return fridays[2]


def add_month(y, m, k):
    m2 = m + k
    return y + (m2 - 1) // 12, (m2 - 1) % 12 + 1


_OFFICIAL_CACHE = {}


def fetch_cffex_official(product: str, ym: str) -> pd.DataFrame:
    """中金所官网实时报价文件，如 http://www.cffex.com.cn/quote_MO.txt"""
    up = product.upper()
    if up not in _OFFICIAL_CACHE:
        from io import BytesIO
        r = requests.get(f"http://www.cffex.com.cn/quote_{up}.txt", headers=HEADERS, timeout=30)
        r.raise_for_status()
        _OFFICIAL_CACHE[up] = pd.read_csv(BytesIO(r.content))
    raw = _OFFICIAL_CACHE[up]
    parts = raw["instrument"].astype(str).str.extract(r"^([A-Z]+)(\d{4})-([CP])-(\d+(?:\.\d+)?)$")
    raw = raw.assign(month=parts[1], cp=parts[2], strike=pd.to_numeric(parts[3], errors="coerce"))
    sub = raw[raw.month == ym]
    if sub.empty:
        return pd.DataFrame()
    num = lambda s: pd.to_numeric(s, errors="coerce").fillna(0)  # noqa: E731
    c = sub[sub.cp == "C"].set_index("strike")
    p = sub[sub.cp == "P"].set_index("strike")
    df = pd.DataFrame({
        "call_bid": num(c["bprice"]), "call_ask": num(c["sprice"]), "call_last": num(c["lastprice"]),
    }).join(pd.DataFrame({
        "put_bid": num(p["bprice"]), "put_ask": num(p["sprice"]), "put_last": num(p["lastprice"]),
    }), how="inner").reset_index().rename(columns={"index": "strike"})
    return df.fillna(0)


def fetch_cffex_chain(product: str, ym: str, notes: list) -> pd.DataFrame:
    """先用中金所官网，失败再用新浪。"""
    try:
        df = fetch_cffex_official(product, ym)
        if not df.empty:
            df["source"] = "cffex"
            return df
    except Exception as e:  # noqa
        notes.append(f"中金所官网 {product}{ym} 失败，改用新浪: {e}")
    df = fetch_sina_chain(product, ym)
    if not df.empty:
        df["source"] = "sina"
    return df


def fetch_sina_chain(product: str, ym: str) -> pd.DataFrame:
    url = "https://stock.finance.sina.com.cn/futures/api/openapi.php/OptionService.getOptionData"
    params = {"type": "futures", "product": product, "exchange": "cffex", "pinzhong": f"{product}{ym}"}
    r = requests.get(url, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    t = r.text
    js = json.loads(t[t.find("{"): t.rfind("}") + 1])
    up = js["result"]["data"]["up"]
    down = js["result"]["data"]["down"]
    if not up or not down:
        return pd.DataFrame()
    c = pd.DataFrame(up).iloc[:, :9]
    c.columns = ["c_bidv", "call_bid", "call_last", "call_ask", "c_askv", "c_oi", "c_chg", "strike", "c_code"]
    p = pd.DataFrame(down).iloc[:, :8]
    p.columns = ["p_bidv", "put_bid", "put_last", "put_ask", "p_askv", "p_oi", "p_chg", "p_code"]
    df = pd.concat([c, p], axis=1)
    for col in ["call_bid", "call_last", "call_ask", "put_bid", "put_last", "put_ask", "strike"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df[df.strike > 0]


def compute_index(product: str, now: dt.datetime, notes: list, save_chain: bool = True):
    """返回 (vix, 诊断信息dict)；失败返回 (None, info)。"""
    terms = []
    info = {}
    for k in range(0, 4):
        y, m = add_month(now.year, now.month, k)
        exp_dt = dt.datetime.combine(third_friday(y, m), dt.time(15, 0), tzinfo=BJ)
        minutes = (exp_dt - now).total_seconds() / 60
        if minutes < ROLL_DAYS * 1440:
            continue
        ym = f"{y % 100:02d}{m:02d}"
        try:
            chain = fetch_cffex_chain(product, ym, notes)
        except Exception as e:  # noqa
            notes.append(f"{product}{ym} 抓取失败: {e}")
            continue
        if chain.empty:
            notes.append(f"{product}{ym} 无数据")
            continue
        if save_chain:
            os.makedirs(os.path.join(DATA, "chains"), exist_ok=True)
            chain.to_csv(os.path.join(DATA, "chains", f"{now:%Y%m%d}_{product}{ym}.csv"), index=False)
        res = term_variance(chain, minutes, RISK_FREE)
        if res is None:
            notes.append(f"{product}{ym} 有效报价不足")
            continue
        terms.append((ym, res, chain["source"].iloc[0]))
        if len(terms) == 2:
            break
    if not terms:
        return None, info
    near = terms[0][1]
    nxt = terms[1][1] if len(terms) > 1 else None
    vix = vix_from_terms(near, nxt)
    info = {
        "near": f"{product}{terms[0][0]}", "near_days": round(near.minutes / 1440, 2), "near_n": near.n_strikes,
        "near_F": round(near.F, 2), "source": terms[0][2],
        "next": f"{product}{terms[1][0]}" if nxt else "", "next_days": round(nxt.minutes / 1440, 2) if nxt else None,
        "next_n": nxt.n_strikes if nxt else None,
    }
    return round(vix, 2), info


def fetch_qvix(notes: list):
    url = "http://1.optbbs.com/d/csv/d/k.csv"
    try:
        r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=60)
        r.raise_for_status()
        from io import StringIO
        raw = pd.read_csv(StringIO(r.content.decode("gbk", errors="ignore")))
    except Exception as e:  # noqa
        notes.append(f"QVIX 下载失败: {e}")
        return None
    out = pd.DataFrame({"date": pd.to_datetime(raw.iloc[:, 0], errors="coerce").dt.date})
    for name, idx in QVIX_COLS.items():
        if idx < raw.shape[1]:
            v = pd.to_numeric(raw.iloc[:, idx], errors="coerce")
            out[name] = v.where(v > 0)
    out = out.dropna(subset=["date"])
    return out.dropna(how="all", subset=[c for c in out.columns if c != "date"])


def upsert(path: str, row: dict):
    df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if not df.empty and "date" in df.columns:
        df = df[df["date"].astype(str) != row["date"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values("date")
    df.to_csv(path, index=False)


CHART_TPL = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --page: #FFFFFF;
  --surface: #F7F7F8;
  --text: #171717;
  --text-muted: #52525B;
  --border: rgba(23, 23, 23, 0.12);
  --series-1: #02743B;
  --series-2: #85FABF;
  --font: "SF Pro Text", "PingFang SC", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #0B0B0C;
    --surface: #171717;
    --text: #E5E5E5;
    --text-muted: #A1A1AA;
    --border: rgba(229, 229, 229, 0.12);
    --series-1: #32F08C;
    --series-2: #02743B;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 24px;
  background: var(--page);
  color: var(--text);
  font: 400 14px/20px var(--font);
}
.card {
  width: 100%;
  max-width: 900px;
  margin: 0 auto;
  padding: 20px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
}
h1 { margin: 0; font: 500 16px/24px var(--font); }
.latest { margin: 4px 0 0; color: var(--text-muted); font: 400 12px/18px var(--mono); }
.legend { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 12px; color: var(--text-muted); font-size: 12px; }
.legend span { display: inline-flex; align-items: center; gap: 4px; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 999px; }
.s1 { background: var(--series-1); }
.s2 { background: var(--series-2); }
.chartWrap { position: relative; margin-top: 16px; }
.chartWrap svg { display: block; width: 100%; height: auto; }
.grid { stroke: var(--border); stroke-width: 1; opacity: .55; }
.tick { fill: var(--text-muted); font: 400 12px var(--font); }
.line { fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.line.s1 { stroke: var(--series-1); }
.line.s2 { stroke: var(--series-2); }
.pt { stroke: var(--surface); stroke-width: 1.5; }
.pt.s1 { fill: var(--series-1); }
.pt.s2 { fill: var(--series-2); }
.cross { stroke: var(--text-muted); stroke-width: 1; stroke-dasharray: 3 3; opacity: 0; pointer-events: none; }
.hoverDot { stroke: var(--surface); stroke-width: 2; opacity: 0; pointer-events: none; }
.hoverDot.s1 { fill: var(--series-1); }
.hoverDot.s2 { fill: var(--series-2); }
.tip {
  position: absolute;
  z-index: 2;
  min-width: 150px;
  padding: 8px 12px;
  color: var(--text);
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, .12);
  pointer-events: none;
  transform: translate(-50%, calc(-100% - 10px));
}
.tipDate { margin-bottom: 4px; color: var(--text-muted); font-size: 12px; }
.tipRow { display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 8px; font-size: 12px; }
.tipRow span { color: var(--text-muted); }
.tipRow b { font: 500 13px/20px var(--mono); font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<main class="card">
  <h1>__TITLE__</h1>
  <p class="latest">__LATEST__</p>
  <div class="legend">
    <span><i class="dot s1"></i>中证1000 VIX</span>
    <span><i class="dot s2"></i>沪深300 VIX</span>
  </div>
  <div class="chartWrap">
    <svg viewBox="0 0 720 320" role="img" aria-label="__TITLE__">
      __GRID__
      __YLABELS__
      __XLABELS__
      __SERIES__
      <line class="cross" x1="0" y1="24" x2="0" y2="256"/>
      <circle class="hoverDot s1" r="4.5" cx="0" cy="0"/>
      <circle class="hoverDot s2" r="4.5" cx="0" cy="0"/>
    </svg>
    <div class="tip" hidden>
      <div class="tipDate"></div>
      <div class="tipRow"><i class="dot s1"></i><span>中证1000</span><b class="v1">—</b></div>
      <div class="tipRow"><i class="dot s2"></i><span>沪深300</span><b class="v2">—</b></div>
    </div>
  </div>
</main>
<script>
(() => {
  const P = __POINTS__;
  const wrap = document.querySelector('.chartWrap');
  const svg = wrap.querySelector('svg');
  const cross = svg.querySelector('.cross');
  const d1 = svg.querySelector('.hoverDot.s1');
  const d2 = svg.querySelector('.hoverDot.s2');
  const tip = wrap.querySelector('.tip');
  const tipDate = tip.querySelector('.tipDate');
  const v1 = tip.querySelector('.v1');
  const v2 = tip.querySelector('.v2');

  const hide = () => {
    cross.style.opacity = 0;
    d1.style.opacity = 0;
    d2.style.opacity = 0;
    tip.hidden = true;
  };

  wrap.addEventListener('mousemove', (ev) => {
    const box = svg.getBoundingClientRect();
    const x = (ev.clientX - box.left) / box.width * 720;
    let best = 0;
    let bestGap = Infinity;
    P.forEach((p, i) => {
      const gap = Math.abs(p.x - x);
      if (gap < bestGap) { bestGap = gap; best = i; }
    });
    const p = P[best];
    cross.setAttribute('x1', p.x);
    cross.setAttribute('x2', p.x);
    cross.style.opacity = 1;
    if (p.y1 === null) { d1.style.opacity = 0; } else {
      d1.setAttribute('cx', p.x);
      d1.setAttribute('cy', p.y1);
      d1.style.opacity = 1;
    }
    if (p.y2 === null) { d2.style.opacity = 0; } else {
      d2.setAttribute('cx', p.x);
      d2.setAttribute('cy', p.y2);
      d2.style.opacity = 1;
    }
    tipDate.textContent = p.date;
    v1.textContent = p.v1 === null ? '—' : p.v1.toFixed(2);
    v2.textContent = p.v2 === null ? '—' : p.v2.toFixed(2);
    tip.style.left = Math.max(12, Math.min(88, p.x / 720 * 100)) + '%';
    const top = Math.min(p.y1 === null ? 320 : p.y1, p.y2 === null ? 320 : p.y2);
    tip.style.top = top / 320 * 100 + '%';
    tip.hidden = false;
  });
  wrap.addEventListener('mouseleave', hide);
})();
</script>
</body>
</html>
"""


def write_chart(csv_path: str, out_path: str, title: str = "A股恐慌指数 VIX 走势") -> bool:
    """把 a_share_vix.csv 画成一张自包含 HTML 走势图，供每次运行后直接打开查看。"""
    df = pd.read_csv(csv_path)
    if "vix_csi1000" not in df.columns or "vix_csi300" not in df.columns:
        return False
    rows = []
    for _, r in df.iterrows():
        d = str(r["date"])
        v1 = float(r["vix_csi1000"]) if pd.notna(r["vix_csi1000"]) else None
        v2 = float(r["vix_csi300"]) if pd.notna(r["vix_csi300"]) else None
        if v1 is None and v2 is None:
            continue
        rows.append((d, v1, v2))
    if not rows:
        return False

    n = len(rows)
    vals = [v for _, a, b in rows for v in (a, b) if v is not None]
    lo = max(0, math.floor((min(vals) - 2) / 10) * 10)
    hi = math.ceil((max(vals) + 2) / 10) * 10
    L, R, T, B = 48, 690, 24, 256
    sx = lambda i: round(L + (R - L) * (i / (n - 1) if n > 1 else 0.5), 1)  # noqa: E731
    sy = lambda v: round(T + (hi - v) / (hi - lo) * (B - T), 1)  # noqa: E731

    step = 10 if hi - lo > 18 else 5
    grid = "".join(f'<line class="grid" x1="{L}" y1="{sy(v)}" x2="{R}" y2="{sy(v)}"/>'
                   for v in range(lo, hi + 1, step))
    ylabels = "".join(f'<text class="tick" x="{L - 8}" y="{sy(v) + 4}" text-anchor="end">{v}</text>'
                      for v in range(lo, hi + 1, step))
    if n <= 6:
        idxs = list(range(n))
    else:
        idxs = sorted({round(k * (n - 1) / 5) for k in range(6)})
    xlabels = []
    for i in idxs:
        anchor = "start" if i == 0 else "end" if i == n - 1 else "middle"
        x = L if i == 0 else R if i == n - 1 else sx(i)
        xlabels.append(f'<text class="tick" x="{x}" y="{B + 20}" text-anchor="{anchor}">{rows[i][0][5:]}</text>')

    # 折线按连续有值的段拆开，缺失值处留空而不是连直线
    series = []
    for key, pos in ((1, "s1"), (2, "s2")):
        pts, dots = [], []
        for i, row in enumerate(rows):
            v = row[key]
            if v is None:
                if len(pts) > 1:
                    series.append(f'<polyline class="line {pos}" points="{" ".join(pts)}"/>')
                pts = []
                continue
            pts.append(f"{sx(i)},{sy(v)}")
            dots.append(f'<circle class="pt {pos}" cx="{sx(i)}" cy="{sy(v)}" r="2.2"/>')
        if len(pts) > 1:
            series.append(f'<polyline class="line {pos}" points="{" ".join(pts)}"/>')
        series.extend(dots)

    points = [{
        "date": row[0], "label": row[0][5:], "x": sx(i),
        "v1": row[1], "v2": row[2],
        "y1": sy(row[1]) if row[1] is not None else None,
        "y2": sy(row[2]) if row[2] is not None else None,
    } for i, row in enumerate(rows)]

    last = rows[-1]
    latest = f"最新 {last[0]}"
    if last[1] is not None:
        latest += f" · 中证1000 {last[1]:.2f}"
    if last[2] is not None:
        latest += f" · 沪深300 {last[2]:.2f}"
    latest += f" · 共 {n} 个交易日"

    html = (CHART_TPL
            .replace("__TITLE__", title)
            .replace("__LATEST__", latest)
            .replace("__GRID__", grid)
            .replace("__YLABELS__", ylabels)
            .replace("__XLABELS__", "".join(xlabels))
            .replace("__SERIES__", "".join(series))
            .replace("__POINTS__", json.dumps(points, ensure_ascii=False)))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return True


def main():
    os.makedirs(DATA, exist_ok=True)
    now = dt.datetime.now(BJ)
    notes = []
    row = {"date": now.strftime("%Y-%m-%d"), "run_time_bj": now.strftime("%Y-%m-%d %H:%M")}

    for product, label in [("mo", "vix_csi1000"), ("io", "vix_csi300")]:
        try:
            v, info = compute_index(product, now, notes)
        except Exception:  # noqa
            notes.append(f"{product} 计算出错: {traceback.format_exc(limit=1)}")
            v, info = None, {}
        row[label] = v
        for k, val in info.items():
            row[f"{label}_{k}"] = val

    q = fetch_qvix(notes)
    if q is not None and not q.empty:
        q.to_csv(os.path.join(DATA, "qvix_history.csv"), index=False)
        last = q.iloc[-1]
        row["qvix_date"] = str(last["date"])
        for name in QVIX_COLS:
            if name in q.columns:
                row[name] = None if pd.isna(last[name]) else round(float(last[name]), 2)

    row["notes"] = " | ".join(notes)
    upsert(os.path.join(DATA, "a_share_vix.csv"), row)
    with open(os.path.join(DATA, "latest.json"), "w", encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False, indent=2, default=str)
    try:
        write_chart(os.path.join(DATA, "a_share_vix.csv"), os.path.join(DATA, "vix_chart.html"))
    except Exception as e:  # noqa
        print(f"图表生成失败: {e}", file=sys.stderr)
    print(json.dumps(row, ensure_ascii=False, indent=2, default=str))

    if row.get("vix_csi1000") is None and row.get("vix_csi300") is None and q is None:
        sys.exit("所有数据源都失败")


if __name__ == "__main__":
    main()
