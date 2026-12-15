"""
每个交易日收盘后运行：
1. 从新浪财经抓取中证1000股指期权（mo）、沪深300股指期权（io）近月、次月的完整报价；
   另用创业板ETF（159915）、科创50ETF（588000）期权计算 vix_cyb、vix_kcb
2. 按 Cboe VIX 方法计算 30 天隐含波动率指数（见 vix_calc.py）
3. 从期权论坛下载 QVIX 各版本，用于核对和历史分位
4. 结果写入 data/ 目录（同一天重复运行会覆盖当天那一行）
"""

import calendar
import datetime as dt
import json
import math
import os
import re
import sys
import time
import traceback

import numpy as np
import pandas as pd
import requests
import tushare as ts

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


def fourth_wednesday(year: int, month: int) -> dt.date:
    """ETF 期权到期日：每月第四个星期三（遇节假日顺延的情况未处理）。"""
    c = calendar.Calendar(firstweekday=calendar.MONDAY)
    weds = [d for d in c.itermonthdates(year, month) if d.weekday() == 2 and d.month == month]
    return weds[3]


ETF_INDEXES = [("cyb", "创业板ETF", "vix_cyb"), ("kcb", "588000", "vix_kcb")]


def _chain_from_records(records) -> pd.DataFrame:
    """records 为 (行权价, 'C'/'P', 买价, 卖价, 最新价)，拼成 term_variance 需要的链。"""
    data = {}
    for strike, cp, bid, ask, last in records:
        if bid > 0 and ask >= bid:
            q = (bid, ask, last)
        elif last > 0:            # 没有有效买卖价（如上交所只有最新价）：用最新价顶替，并让买价>0 以便通过虚值筛选
            q = (last, last, last)
        else:
            continue
        data.setdefault(strike, {})[cp] = q
    rows = []
    for strike in sorted(data):
        item = data[strike]
        c = item.get("C", (0, 0, 0))
        p = item.get("P", (0, 0, 0))
        rows.append({"strike": strike, "call_bid": c[0], "call_ask": c[1], "call_last": c[2],
                     "put_bid": p[0], "put_ask": p[1], "put_last": p[2]})
    return pd.DataFrame(rows)


def fetch_sina_option_quotes(codes) -> dict:
    """新浪 ETF 期权报价：CON_OP_<code>，字段 1/2/3 分别为买价、卖价、最新价。"""
    out = {}
    for i in range(0, len(codes), 40):
        chunk = codes[i:i + 40]
        url = "https://hq.sinajs.cn/list=" + ",".join("CON_OP_" + c for c in chunk)
        r = _get_retry(url, headers={**HEADERS, "Referer": "https://finance.sina.com.cn/"}, timeout=30)
        r.encoding = "gbk"
        for line in r.text.splitlines():
            if '="' not in line:
                continue
            head, body = line.split('="', 1)
            vals = body.rstrip('";').split(",")
            if len(vals) < 4:
                continue
            try:
                out[head.rsplit("CON_OP_", 1)[-1]] = (float(vals[1]), float(vals[2]), float(vals[3]))
            except ValueError:
                continue
    return out


_SZSE_CACHE = None


def _get_retry(url, tries=3, **kwargs):
    """带重试的 GET。交易所接口对海外 IP（如 GitHub Actions）常偶发 ConnectionReset，
    不重试会直接丢掉近月合约，导致回退到远月、VIX 数值偏差明显。"""
    last = None
    for i in range(tries):
        try:
            return requests.get(url, **kwargs)
        except requests.RequestException as e:  # noqa: PERF203
            last = e
            if i + 1 < tries:
                time.sleep(2 * (i + 1))
    raise last


def fetch_szse_options() -> pd.DataFrame:
    """深交所期权合约列表（含标的、类型、行权价、到期日），带进程内缓存。"""
    global _SZSE_CACHE
    if _SZSE_CACHE is not None:
        return _SZSE_CACHE
    url = "http://www.szse.cn/api/report/ShowReport/data"
    params = {"SHOWTYPE": "JSON", "CATALOGID": "ysplbrb", "TABKEY": "tab1", "PAGENO": "1"}
    js = _get_retry(url, params=params, headers={**HEADERS, "Referer": "http://www.szse.cn/"}, timeout=30).json()
    pages = js[0]["metadata"]["pagecount"]
    rows = list(js[0]["data"])
    for page in range(2, pages + 1):
        params["PAGENO"] = str(page)
        js = _get_retry(url, params=params, headers={**HEADERS, "Referer": "http://www.szse.cn/"}, timeout=30).json()
        rows += js[0]["data"]
    df = pd.DataFrame(rows)
    df["strike"] = pd.to_numeric(df["xqj"], errors="coerce")
    df["expiry"] = pd.to_datetime(df["xqrq"], errors="coerce").dt.date
    _SZSE_CACHE = df.dropna(subset=["strike", "expiry"])
    return _SZSE_CACHE


def szse_chain(year: int, month: int, underlying: str):
    """创业板ETF 期权：合约来自深交所，报价来自新浪。"""
    df = fetch_szse_options()
    sub = df[(df["bdmc"] == underlying) & (df["expiry"].map(lambda d: (d.year, d.month) == (year, month)))]
    if sub.empty:
        return None, None
    quotes = fetch_sina_option_quotes(list(sub["hydm"]))
    records = []
    for _, r in sub.iterrows():
        bid, ask, last = quotes.get(r["hydm"], (0.0, 0.0, 0.0))
        records.append((r["strike"], "C" if r["hylx"] == "认购" else "P", bid, ask, last))
    chain = _chain_from_records(records)
    if chain.empty:
        return None, None
    chain["source"] = "szse+sina"
    return min(sub["expiry"]), chain


def sse_chain(year: int, month: int, underlying: str):
    """上交所 ETF 期权（科创50）：合约与最新价来自上证云行情，无买卖价，用最新价代替。"""
    url = f"http://yunhq.sse.com.cn:32041/v1/sho/list/tstyle/{underlying}_{month}"
    r = _get_retry(url, params={"select": "contractid,last,chg_rate,presetpx,exepx"},
                   headers={**HEADERS, "Referer": "http://www.sse.com.cn/"}, timeout=30)
    lst = (r.json() or {}).get("list") or []
    records = []
    for item in lst:
        cid, last = str(item[0]), float(item[1] or 0)
        m = re.match(r"^\d{6}([CP])\d{4}[A-Z](\d+)$", cid)
        if not m:
            continue
        records.append((int(m.group(2)) / 1000, m.group(1), 0.0, 0.0, last))
    chain = _chain_from_records(records)
    if chain.empty:
        return None, None
    chain["source"] = "sse"
    return fourth_wednesday(year, month), chain


def compute_etf_index(kind: str, underlying: str, now: dt.datetime, notes: list):
    """返回 (vix, 诊断信息)；失败返回 (None, info)。"""
    terms = []
    info = {}
    fetch = szse_chain if kind == "cyb" else sse_chain
    for k in range(0, 4):
        y, m = add_month(now.year, now.month, k)
        try:
            exp, chain = fetch(y, m, underlying)
        except Exception as e:  # noqa
            notes.append(f"{underlying}{y % 100:02d}{m:02d} 抓取失败: {e}")
            continue
        if chain is None:
            continue
        exp_dt = dt.datetime.combine(exp, dt.time(15, 0), tzinfo=BJ)
        minutes = (exp_dt - now).total_seconds() / 60
        if minutes < ROLL_DAYS * 1440:
            continue
        os.makedirs(os.path.join(DATA, "chains"), exist_ok=True)
        chain.to_csv(os.path.join(DATA, "chains", f"{now:%Y%m%d}_{kind}{y % 100:02d}{m:02d}.csv"), index=False)
        res = term_variance(chain, minutes, RISK_FREE)
        if res is None:
            notes.append(f"{underlying}{y % 100:02d}{m:02d} 有效报价不足")
            continue
        terms.append((f"{y % 100:02d}{m:02d}", res, chain["source"].iloc[0]))
        if len(terms) == 2:
            break
    if not terms:
        return None, info
    near = terms[0][1]
    nxt = terms[1][1] if len(terms) > 1 else None
    vix = vix_from_terms(near, nxt)
    info = {
        "near": f"{underlying}-{terms[0][0]}", "near_days": round(near.minutes / 1440, 2), "near_n": near.n_strikes,
        "near_F": round(near.F, 2), "source": terms[0][2],
        "next": f"{underlying}-{terms[1][0]}" if nxt else "",
        "next_days": round(nxt.minutes / 1440, 2) if nxt else None,
        "next_n": nxt.n_strikes if nxt else None,
    }
    return round(vix, 2), info


# ---------- 情绪价格参考分 P（中证全指 000985）----------
# 算法来自 A_share_sentiment_monitoring 项目的 sentiment.py：
# P = 0.5 * 动量20日分位 + 0.5 * (100 - 下行半波动分位)，分位基于过去 756 个交易日、不含当日。
# 中证全指 000985 日线来自腾讯行情（国内站点，直连即可）；取最近 2000 个交易日足够覆盖 756 日窗口
ZZQA_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000985,day,,,2000,qfq"
P_WINDOW, P_MIN_HISTORY = 756, 252

# tushare：复用 stock_skill 的 token 与代理网关；可通过环境变量覆盖（公开仓库建议用 Actions secret）
TUSHARE_TOKEN = os.environ.get("TUSHARE_TOKEN", "42681a486e6c4b31ae80d052d237543e")
TUSHARE_GATEWAY = os.environ.get("TUSHARE_GATEWAY", "https://ts.gyzcloud.top/api")
# 完整情绪指数 S 的 6 因子权重与反向因子（对齐 A 股情绪体系复算包）
S_WEIGHTS = {"breadth": .20, "ma20": .15, "momentum": .20,
             "tail5": .15, "downvol": .20, "leverage": .10}
S_REVERSE = {"tail5", "downvol"}  # 越高越差，分位取反

_TS_PRO = None


def get_tushare_pro():
    """单例 tushare pro 客户端：set_token 后切到代理网关（官方网关对该 token 鉴权失败）。"""
    global _TS_PRO
    if _TS_PRO is None:
        ts.set_token(TUSHARE_TOKEN)
        _TS_PRO = ts.pro_api()
        _TS_PRO._DataApi__http_url = TUSHARE_GATEWAY
    return _TS_PRO


def _is_a_share(code: str) -> bool:
    """是否沪深 A 股（剔除北交所、指数、ETF/基金）：60/68 开头.SH，00/30 开头.SZ。"""
    if not isinstance(code, str) or not code.endswith((".SH", ".SZ")):
        return False
    b = code.split(".")[0]
    if b.startswith(("510", "511", "512", "513", "515", "516", "518", "588",
                     "159", "160", "161", "162", "163", "164", "165", "166", "167", "168", "169")):
        return False
    if code.endswith(".SH") and not b.startswith(("60", "68")):
        return False
    if code.endswith(".SZ") and not b.startswith(("00", "30")):
        return False
    return True


def fetch_zzqa_index(notes: list) -> pd.DataFrame:
    """抓中证全指 000985 日线，缓存到 data/index_000985.csv；失败时回退到缓存。"""
    cache = os.path.join(DATA, "index_000985.csv")
    try:
        # 腾讯行情为国内站点，强制直连，避免被本机代理（127.0.0.1:10818）拦截
        r = requests.get(ZZQA_URL, headers=HEADERS, timeout=40,
                         proxies={"http": None, "https": None})
        r.raise_for_status()
        d = (r.json() or {}).get("data") or {}
        sub = d.get("sh000985", {}) if isinstance(d, dict) else {}
        arr = sub.get("qfqday") or sub.get("day") or []
        if not arr:
            raise ValueError("返回为空")
        # 腾讯字段顺序：[date, open, close, high, low, volume, ...]
        df = pd.DataFrame([(row[0], row[2]) for row in arr if len(row) > 2],
                          columns=["date", "close"])
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        df = df.dropna().drop_duplicates("date").sort_values("date")
        df.to_csv(cache, index=False)
        return df
    except Exception as e:  # noqa
        notes.append(f"000985 抓取失败，回退缓存: {e}")
        if os.path.exists(cache):
            return pd.read_csv(cache)
        raise


def _rank_past(s: pd.Series, window: int = P_WINDOW, minimum: int = P_MIN_HISTORY) -> pd.Series:
    """每个值在其之前 window 个观测中的分位（0-100），不含自身；需至少 minimum 个有效点。"""
    values = s.to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    if not len(finite):
        return pd.Series(result, index=s.index)
    first = finite[0]
    for i, v in enumerate(values):
        if not np.isfinite(v):
            continue
        past = values[max(first, i - window):i]
        good = past[np.isfinite(past)]
        if len(good) < minimum or len(good) < .95 * len(past):
            continue
        result[i] = 100 * ((good < v).sum() + .5 * (good == v).sum()) / len(good)
    return pd.Series(result, index=s.index)


def compute_p_series(df: pd.DataFrame) -> pd.DataFrame:
    """输入 000985 日线(date,close)，返回每日 sentiment_p 及两个分项分位。"""
    x = df.copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x.sort_values("date").set_index("date")
    close = x["close"].astype(float)
    x["momentum"] = close.pct_change(20)
    r1 = close.pct_change()
    x["downvol"] = np.sqrt(252 * r1.clip(upper=0).pow(2).rolling(20, min_periods=20).mean())
    x["q_momentum"] = _rank_past(x["momentum"])
    x["q_downvol"] = 100 - _rank_past(x["downvol"])   # 下行波动越高越差，反向
    x["sentiment_p"] = 0.5 * x["q_momentum"] + 0.5 * x["q_downvol"]
    return x[["sentiment_p", "q_momentum", "q_downvol"]].reset_index()


def _backfill_sentiment_p(p_df: pd.DataFrame):
    """把历史 sentiment_p 回填进 a_share_vix.csv（每行精确匹配该交易日，不借用前值）。"""
    path = os.path.join(DATA, "a_share_vix.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    p = p_df.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d")
    p = p.sort_values("date")
    pmap = {d: (pv, qm, qd) for d, pv, qm, qd in
            zip(p["date"], p["sentiment_p"], p["q_momentum"], p["q_downvol"])}

    looked = [pmap.get(str(d)) for d in df["date"]]
    df["sentiment_p"] = [round(float(v[0]), 2) if v is not None and pd.notna(v[0]) else None for v in looked]
    df["sentiment_p_mom_q"] = [round(float(v[1]), 2) if v is not None and pd.notna(v[1]) else None for v in looked]
    df["sentiment_p_downvol_q"] = [round(float(v[2]), 2) if v is not None and pd.notna(v[2]) else None for v in looked]
    df.to_csv(path, index=False)


# ---------- 完整情绪指数 S：6 因子（价格 + 广度 + 资金） ----------
# 历史 market_factors.csv / daily_recent.csv 由 tools/backfill_market_factors.py 一次性生成
# （广度/均线/尾部来自 stock_skill 的 a_share.db，margin 来自 tushare），此处每日只增量更新。

MF_COLS = ["date", "n_up", "n_down", "n_flat", "n_traded", "n_above_ma20",
           "n_ma20", "n_drop5", "amount_yuan", "margin_buy", "margin_repay"]


def _agg_daily_one(daily_df: pd.DataFrame) -> dict:
    """单日全市场 daily -> 广度/尾部/成交额聚合（沪深 A 股口径）。"""
    d = daily_df[daily_df["ts_code"].map(_is_a_share)].copy()
    d["pct_chg"] = pd.to_numeric(d["pct_chg"], errors="coerce")
    d["amount"] = pd.to_numeric(d["amount"], errors="coerce")
    d = d.dropna(subset=["pct_chg"])
    pc = d["pct_chg"]
    return {
        "n_up": int((pc > 0.005).sum()), "n_down": int((pc < -0.005).sum()),
        "n_flat": int(((pc >= -0.005) & (pc <= 0.005)).sum()),
        "n_traded": int(len(d)), "n_drop5": int((pc <= -5).sum()),
        "amount_yuan": float(d["amount"].sum() * 1000),  # tushare amount 单位千元 -> 元
    }


def _ma20_agg(recent: pd.DataFrame, target_date: str) -> dict:
    """从最近逐股 close 缓存算 target_date 的站上 20 日线占比聚合。"""
    d = recent[recent["date"] <= target_date].copy()
    d = d.sort_values(["ts_code", "date"])
    d["ma20"] = d.groupby("ts_code")["close"].transform(
        lambda s: s.rolling(20, min_periods=20).mean())
    td = d[d["date"] == target_date].dropna(subset=["ma20"])
    return {"n_above_ma20": int((td["close"] > td["ma20"]).sum()), "n_ma20": int(len(td))}


EM_MARGIN_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def fetch_em_margin(notes: list, lookback: int = 90) -> dict:
    """东方财富融资融券历史（沪深两市合计，单次请求），返回 {日期: (融资买入额, 融资偿还额)}，单位元。

    tushare 的融资数据要等到 T+1 晚上才齐，当天收盘后经常整段为空，会让情绪指数 S 一直算不出来。
    东方财富 RPTA_RZRQ_LSHJ 更新更早，作为兜底。字段 RZMRE=融资买入额、RZCHE=融资偿还额。
    与 tushare 沪深两市合计口径实测相差约 0.3%（东财含北交所），对 leverage 分位影响可忽略。
    """
    params = {"reportName": "RPTA_RZRQ_LSHJ", "columns": "ALL", "source": "WEB",
              "sortColumns": "DIM_DATE", "sortTypes": "-1",
              "pageNumber": "1", "pageSize": str(lookback), "filter": ""}
    try:
        r = _get_retry(EM_MARGIN_URL, params=params, timeout=30,
                       headers={**HEADERS, "Referer": "https://data.eastmoney.com/rzrq/total.html"})
        rows = (r.json().get("result") or {}).get("data") or []
        out = {}
        for it in rows:
            ds = str(it.get("DIM_DATE") or "")[:10]
            buy, repay = it.get("RZMRE"), it.get("RZCHE")
            if ds and buy is not None and repay is not None:
                out[ds] = (float(buy), float(repay))
        return out
    except Exception as e:  # noqa
        notes.append(f"东财融资数据兜底失败: {e}")
        return {}


def update_market_factors(notes: list, zzqa: pd.DataFrame | None = None,
                          lookback: int = 30, margin_days: int = 60):
    """回补式增量：补齐最近 lookback 个交易日里缺失的 daily，并整体回刷最近 margin_days 天的融资数据。

    T 日融资融券数据要到 T+1 上午才披露，所以 T 日跑时该行 margin 暂为空；下次运行会通过
    批量回刷补上，从而 T+1 日可算出 T 日的完整 S（S 延后一个交易日）。旧做法只写当天一行，
    会导致 margin 永久缺失、daily 缺口不补（leverage 的 5 日滚动会连锁 NaN），这里一并修正。
    """
    mf_path = os.path.join(DATA, "market_factors.csv")
    dr_path = os.path.join(DATA, "daily_recent.csv")
    try:
        pro = get_tushare_pro()
        old = pd.read_csv(mf_path) if os.path.exists(mf_path) else pd.DataFrame()
        existing = set(old["date"].astype(str)) if (not old.empty and "date" in old.columns) else set()

        # 参照交易日：用 000985 日期（只含真实交易日，且盘中含当天）
        if zzqa is None:
            zzqa = fetch_zzqa_index(notes)
        today = dt.date.today().strftime("%Y-%m-%d")
        z_dates = [d for d in pd.to_datetime(zzqa["date"]).dt.strftime("%Y-%m-%d") if d <= today]
        missing = [d for d in z_dates[-lookback:] if d not in existing]

        # 1) 补齐缺失日的 daily（广度/均线/尾部/成交额）
        recent = pd.read_csv(dr_path) if os.path.exists(dr_path) else pd.DataFrame()
        new_rows = []
        for ds in missing:
            try:
                daily = pro.daily(trade_date=ds.replace("-", ""))
            except Exception as e:  # noqa
                notes.append(f"market: {ds} daily 拉取失败 {e}")
                continue
            if daily is None or daily.empty:
                continue  # 该日数据尚未出，下次再补
            agg = _agg_daily_one(daily)
            add = daily[daily["ts_code"].map(_is_a_share)][["ts_code", "close", "pct_chg"]].copy()
            add["date"] = ds
            add["close"] = pd.to_numeric(add["close"], errors="coerce")
            add["pct_chg"] = pd.to_numeric(add["pct_chg"], errors="coerce")
            add = add.dropna(subset=["close", "pct_chg"])
            recent = pd.concat([recent, add], ignore_index=True).drop_duplicates(["date", "ts_code"])
            agg.update(_ma20_agg(recent, ds))
            agg["date"] = ds
            new_rows.append({c: agg.get(c) for c in MF_COLS})

        if new_rows:
            add_df = pd.DataFrame(new_rows)
            old = pd.concat([old, add_df], ignore_index=True) if not old.empty else add_df
            old = old.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)

        # 2) 维护最近 35 天逐股 close 缓存（供次日算 ma20）
        if not recent.empty:
            keep = sorted(recent["date"].dropna().unique())[-35:]
            recent[recent["date"].isin(keep)].sort_values(["ts_code", "date"]).to_csv(dr_path, index=False)

        # 3) 整体回刷最近 margin_days 天的融资数据（沪深汇总，剔北交所）
        if not old.empty:
            start = (dt.date.today() - dt.timedelta(days=margin_days)).strftime("%Y%m%d")
            end = dt.date.today().strftime("%Y%m%d")
            mmap = {}
            try:
                m = pro.margin(start_date=start, end_date=end)
            except Exception as e:  # noqa
                m = None
                notes.append(f"market: margin 批量拉取失败 {e}")
            if m is not None and not m.empty:
                m = m[m["exchange_id"].isin(["SSE", "SZSE"])]
                mg = m.groupby("trade_date").agg(
                    margin_buy=("rzmre", "sum"), margin_repay=("rzche", "sum")).reset_index()
                mmap = {d: (b, r) for d, b, r in zip(
                    pd.to_datetime(mg["trade_date"]).dt.strftime("%Y-%m-%d"),
                    mg["margin_buy"], mg["margin_repay"])}
            # tushare 缺的日期用东方财富补，否则 T 日的 S 要拖到 T+1 晚上才能算出来
            need = [str(r["date"]) for _, r in old.iterrows()
                    if str(r["date"]) not in mmap and pd.isna(r["margin_buy"])]
            if need:
                em = fetch_em_margin(notes)
                got = [d for d in need if d in em]
                for d in got:
                    mmap.setdefault(d, em[d])   # tushare 已有的日期不覆盖
                if got:
                    notes.append(f"tushare 无融资数据，已用东财补 {len(got)} 天")
            for i, r in old.iterrows():
                d = str(r["date"])
                if d in mmap:
                    old.at[i, "margin_buy"], old.at[i, "margin_repay"] = mmap[d]

        if not old.empty:
            old.to_csv(mf_path, index=False)
    except Exception as e:  # noqa
        notes.append(f"market 更新失败: {e}")


def compute_s_series(price_df: pd.DataFrame, mkt_df: pd.DataFrame) -> pd.DataFrame:
    """合并 000985 日线与 market_factors，算 6 因子分位及完整情绪指数 S。"""
    x = price_df.copy()
    x["date"] = pd.to_datetime(x["date"])
    m = mkt_df.copy(); m["date"] = pd.to_datetime(m["date"])
    x = x.merge(m, on="date", how="left").sort_values("date").set_index("date")
    close = x["close"].astype(float)
    x["momentum"] = close.pct_change(20)
    r1 = close.pct_change()
    x["downvol"] = np.sqrt(252 * r1.clip(upper=0).pow(2).rolling(20, min_periods=20).mean())
    x["breadth"] = (x["n_up"] - x["n_down"]) / x["n_traded"]
    x["ma20"] = x["n_above_ma20"] / x["n_ma20"]
    x["tail5"] = x["n_drop5"] / x["n_traded"]
    net = x["margin_buy"] - x["margin_repay"]
    x["leverage"] = (net.rolling(5, min_periods=5).sum() /
                     x["amount_yuan"].rolling(5, min_periods=5).sum())
    for f in S_WEIGHTS:
        q = _rank_past(x[f])
        if f in S_REVERSE:
            q = 100 - q
        x[f"q_{f}"] = q
    qcols = [f"q_{f}" for f in S_WEIGHTS]
    x["sentiment_s"] = sum(x[f"q_{f}"] * w for f, w in S_WEIGHTS.items())
    x.loc[x[qcols].isna().any(axis=1), "sentiment_s"] = np.nan
    return x[["sentiment_s"] + qcols].reset_index()


def _backfill_sentiment_s(s_df: pd.DataFrame):
    """把历史 sentiment_s 及 6 因子分位回填进 a_share_vix.csv（每行精确匹配该交易日，不借用前值）。"""
    path = os.path.join(DATA, "a_share_vix.csv")
    if not os.path.exists(path) or s_df is None or s_df.empty:
        return
    df = pd.read_csv(path)
    s = s_df.copy()
    s["date"] = pd.to_datetime(s["date"]).dt.strftime("%Y-%m-%d")
    s = s.sort_values("date")
    qcols = [f"q_{f}" for f in S_WEIGHTS]
    smap = {row[0]: row for row in zip(s["date"], s["sentiment_s"], *[s[c] for c in qcols])}

    looked = [smap.get(str(d)) for d in df["date"]]
    df["sentiment_s"] = [round(float(r[1]), 2) if r is not None and pd.notna(r[1]) else None for r in looked]
    for i, f in enumerate(S_WEIGHTS):
        df[f"sentiment_s_{f}_q"] = [round(float(r[2 + i]), 2) if r is not None and pd.notna(r[2 + i]) else None for r in looked]
    df.to_csv(path, index=False)


_OFFICIAL_CACHE = {}


def _ts_option_vix(daily: pd.DataFrame, basic: pd.DataFrame, trade_date: str, opt_code: str):
    """用 tushare 期权日线回算某个交易日的 30 天 VIX，返回 (vix, info)。

    与实时路径的区别：tushare 只给收盘价、没有买卖价，所以用收盘价同时充当买价/卖价/最新价
    （与上交所 ETF 期权"仅有最新价"的处理一致）。实测与中间价口径相差约 1%。
    opt_code：OP000852.SH=中证1000（对应 MO），OP000300.SH=沪深300（对应 IO），
    OP159915.SZ=创业板ETF，OP588000.SH=科创50ETF。
    """
    if daily is None or daily.empty or "close" not in daily.columns:
        return None, {}
    d = daily.copy()
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    sub = basic[basic["opt_code"] == opt_code]
    m = d.merge(sub[["ts_code", "call_put", "exercise_price", "maturity_date"]],
                on="ts_code", how="inner")
    now = dt.datetime.combine(pd.to_datetime(trade_date).date(), dt.time(15, 0))
    m["days"] = (m["maturity_date"] - now).dt.total_seconds() / 86400

    terms = []
    for mat in sorted(m.loc[m["days"] >= ROLL_DAYS, "maturity_date"].unique()):
        ch = m[m["maturity_date"] == mat]
        recs = [(r["exercise_price"], r["call_put"], r["close"], r["close"], r["close"])
                for _, r in ch.iterrows() if pd.notna(r["close"]) and r["close"] > 0]
        chain = _chain_from_records(recs)
        if chain.empty:
            continue
        exp = pd.to_datetime(mat).date()
        minutes = (dt.datetime.combine(exp, dt.time(15, 0)) - now).total_seconds() / 60
        res = term_variance(chain, minutes, RISK_FREE)
        if res is None:
            continue
        terms.append((mat, res))
        if len(terms) == 2:
            break
    if not terms:
        return None, {}
    near = terms[0][1]
    nxt = terms[1][1] if len(terms) > 1 else None
    ym = lambda x: pd.to_datetime(x).strftime("%y%m")  # noqa: E731
    info = {"near": ym(terms[0][0]), "near_days": round(near.minutes / 1440, 2),
            "near_n": near.n_strikes, "near_F": round(near.F, 2), "source": "tushare",
            "next": ym(terms[1][0]) if nxt else "",
            "next_days": round(nxt.minutes / 1440, 2) if nxt else None,
            "next_n": nxt.n_strikes if nxt else None}
    return round(vix_from_terms(near, nxt), 2), info


_TS_BACKFILL_TARGETS = [
    # (交易所, opt_code, 写入字段)
    ("CFFEX", "OP000852.SH", "vix_csi1000"),
    ("CFFEX", "OP000300.SH", "vix_csi300"),
    ("SZSE", "OP159915.SZ", "vix_cyb"),
    ("SSE", "OP588000.SH", "vix_kcb"),
]


def backfill_missing_vix(notes: list, zzqa: pd.DataFrame, lookback: int = 30) -> int:
    """回补最近 lookback 个交易日里 a_share_vix.csv 空缺或残缺的行，返回实际补上的行数。

    正常情况下每天收盘后由定时任务写入一行；但 Actions 偶发丢任务、本地漏跑，就会永久留空档
    （表现就是图表里某个交易日不见了，或者某条线在那里断开）。这里用 tushare 期权日线把缺口补上：
    中金所 MO/IO 复算 vix_csi1000 / vix_csi300，深交所 159915、上交所 588000 的 ETF 期权复算
    vix_cyb / vix_kcb。已有值不会被覆盖，只补空着的字段。
    """
    path = os.path.join(DATA, "a_share_vix.csv")
    if zzqa is None or zzqa.empty or not os.path.exists(path):
        return 0
    labels = [t[2] for t in _TS_BACKFILL_TARGETS]
    df = pd.read_csv(path)
    today = dt.date.today().strftime("%Y-%m-%d")
    z_dates = [d for d in pd.to_datetime(zzqa["date"]).dt.strftime("%Y-%m-%d") if d <= today]

    def _incomplete(d: str) -> bool:
        hit = df[df["date"].astype(str) == d]
        if hit.empty:
            return True
        row = hit.iloc[-1]
        return any(pd.isna(row.get(k)) for k in labels)

    todo = [d for d in z_dates[-lookback:] if _incomplete(d)]
    if not todo:
        return 0

    fixed = 0
    try:
        pro = get_tushare_pro()
        basics = {}
        for ex in dict.fromkeys(t[0] for t in _TS_BACKFILL_TARGETS):
            b = pro.opt_basic(exchange=ex)
            b["maturity_date"] = pd.to_datetime(b["maturity_date"])
            b["exercise_price"] = pd.to_numeric(b["exercise_price"], errors="coerce")
            basics[ex] = b
        for ds in todo:
            dailies = {}
            for ex in basics:
                try:
                    # 一天每个交易所只拉一次全市场期权日线，同交易所的标的共用
                    dailies[ex] = pro.opt_daily(trade_date=ds.replace("-", ""), exchange=ex)
                except Exception as e:  # noqa
                    notes.append(f"回补 {ds} {ex} 期权日线拉取失败 {e}")
                    dailies[ex] = None
            hit = df[df["date"].astype(str) == ds]
            r = {} if hit.empty else {k: (None if pd.isna(v) else v) for k, v in hit.iloc[-1].items()}
            r["date"] = ds
            r.setdefault("run_time_bj", f"{ds} 15:00")
            filled = False
            for ex, opt_code, label in _TS_BACKFILL_TARGETS:
                if r.get(label) is not None:   # 已有真实值就不动，避免把盘中数据抹成空
                    continue
                try:
                    v, info = _ts_option_vix(dailies.get(ex), basics[ex], ds, opt_code)
                except Exception as e:  # noqa
                    notes.append(f"回补 {ds} {label} 失败 {e}")
                    v, info = None, {}
                if v is None:
                    continue
                r[label] = v
                for k, val in info.items():
                    r[f"{label}_{k}"] = val
                filled = True
            if not filled:
                continue
            if not r.get("notes"):
                r["notes"] = "tushare 回补"
            upsert(path, r)
            df = pd.read_csv(path)
            fixed += 1
        if fixed:
            notes.append(f"已用 tushare 回补 {fixed} 个交易日: {','.join(todo)}")
    except Exception:  # noqa
        notes.append(f"回补缺失交易日失败: {traceback.format_exc(limit=1)}")
    return fixed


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
  --series-3: #05994F;
  --series-4: #2563EB;
  --series-5: #EA580C;
  --series-6: #9333EA;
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
    --series-3: #0AB861;
    --series-4: #64B4FF;
    --series-5: #FB923C;
    --series-6: #C084FC;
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
.s3 { background: var(--series-3); }
.s4 { background: var(--series-4); }
.s5 { background: var(--series-5); }
.s6 { background: var(--series-6); }
.chartWrap { position: relative; margin-top: 16px; }
.chartWrap svg { display: block; width: 100%; height: auto; }
.grid { stroke: var(--border); stroke-width: 1; opacity: .55; }
.tick { fill: var(--text-muted); font: 400 12px var(--font); }
.line { fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.line.s1 { stroke: var(--series-1); }
.line.s2 { stroke: var(--series-2); }
.line.s3 { stroke: var(--series-3); }
.line.s4 { stroke: var(--series-4); }
.line.s5 { stroke: var(--series-5); }
.line.s6 { stroke: var(--series-6); }
.pt { stroke: var(--surface); stroke-width: 1.5; }
.pt.s1 { fill: var(--series-1); }
.pt.s2 { fill: var(--series-2); }
.pt.s3 { fill: var(--series-3); }
.pt.s4 { fill: var(--series-4); }
.pt.s5 { fill: var(--series-5); }
.pt.s6 { fill: var(--series-6); }
.cross { stroke: var(--text-muted); stroke-width: 1; stroke-dasharray: 3 3; opacity: 0; pointer-events: none; }
.hoverDot { stroke: var(--surface); stroke-width: 2; opacity: 0; pointer-events: none; }
.hoverDot.s1 { fill: var(--series-1); }
.hoverDot.s2 { fill: var(--series-2); }
.hoverDot.s3 { fill: var(--series-3); }
.hoverDot.s4 { fill: var(--series-4); }
.hoverDot.s5 { fill: var(--series-5); }
.hoverDot.s6 { fill: var(--series-6); }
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
    <span><i class="dot s3"></i>创业板ETF VIX</span>
    <span><i class="dot s4"></i>科创50ETF VIX</span>
    <span><i class="dot s5"></i>情绪P(000985)</span>
    <span><i class="dot s6"></i>情绪S(6因子)</span>
  </div>
  <div class="chartWrap">
    <svg viewBox="0 0 720 320" role="img" aria-label="__TITLE__">
      __GRID__
      __YLABELS__
      __Y2LABELS__
      __XLABELS__
      __SERIES__
      <line class="cross" x1="0" y1="24" x2="0" y2="256"/>
      <circle class="hoverDot s1" r="4.5" cx="0" cy="0"/>
      <circle class="hoverDot s2" r="4.5" cx="0" cy="0"/>
      <circle class="hoverDot s3" r="4.5" cx="0" cy="0"/>
      <circle class="hoverDot s4" r="4.5" cx="0" cy="0"/>
      <circle class="hoverDot s5" r="4.5" cx="0" cy="0"/>
      <circle class="hoverDot s6" r="4.5" cx="0" cy="0"/>
    </svg>
    <div class="tip" hidden>
      <div class="tipDate"></div>
      <div class="tipRow"><i class="dot s1"></i><span>中证1000</span><b class="v1">—</b></div>
      <div class="tipRow"><i class="dot s2"></i><span>沪深300</span><b class="v2">—</b></div>
      <div class="tipRow"><i class="dot s3"></i><span>创业板ETF</span><b class="v3">—</b></div>
      <div class="tipRow"><i class="dot s4"></i><span>科创50ETF</span><b class="v4">—</b></div>
      <div class="tipRow"><i class="dot s5"></i><span>情绪P</span><b class="v5">—</b></div>
      <div class="tipRow"><i class="dot s6"></i><span>情绪S</span><b class="v6">—</b></div>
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
  const d3 = svg.querySelector('.hoverDot.s3');
  const d4 = svg.querySelector('.hoverDot.s4');
  const d5 = svg.querySelector('.hoverDot.s5');
  const d6 = svg.querySelector('.hoverDot.s6');
  const tip = wrap.querySelector('.tip');
  const tipDate = tip.querySelector('.tipDate');
  const v1 = tip.querySelector('.v1');
  const v2 = tip.querySelector('.v2');
  const v3 = tip.querySelector('.v3');
  const v4 = tip.querySelector('.v4');
  const v5 = tip.querySelector('.v5');
  const v6 = tip.querySelector('.v6');

  const hide = () => {
    cross.style.opacity = 0;
    d1.style.opacity = 0;
    d2.style.opacity = 0;
    d3.style.opacity = 0;
    d4.style.opacity = 0;
    d5.style.opacity = 0;
    d6.style.opacity = 0;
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
    if (p.y3 === null) { d3.style.opacity = 0; } else {
      d3.setAttribute('cx', p.x);
      d3.setAttribute('cy', p.y3);
      d3.style.opacity = 1;
    }
    if (p.y4 === null) { d4.style.opacity = 0; } else {
      d4.setAttribute('cx', p.x);
      d4.setAttribute('cy', p.y4);
      d4.style.opacity = 1;
    }
    if (p.y5 === null) { d5.style.opacity = 0; } else {
      d5.setAttribute('cx', p.x);
      d5.setAttribute('cy', p.y5);
      d5.style.opacity = 1;
    }
    if (p.y6 === null) { d6.style.opacity = 0; } else {
      d6.setAttribute('cx', p.x);
      d6.setAttribute('cy', p.y6);
      d6.style.opacity = 1;
    }
    tipDate.textContent = p.date;
    v1.textContent = p.v1 === null ? '—' : p.v1.toFixed(2);
    v2.textContent = p.v2 === null ? '—' : p.v2.toFixed(2);
    v3.textContent = p.v3 === null ? '—' : p.v3.toFixed(2);
    v4.textContent = p.v4 === null ? '—' : p.v4.toFixed(2);
    v5.textContent = p.v5 === null ? '—' : p.v5.toFixed(2);
    v6.textContent = p.v6 === null ? '—' : p.v6.toFixed(2);
    tip.style.left = Math.max(12, Math.min(88, p.x / 720 * 100)) + '%';
    const top = Math.min(
      p.y1 === null ? 320 : p.y1, p.y2 === null ? 320 : p.y2,
      p.y3 === null ? 320 : p.y3, p.y4 === null ? 320 : p.y4,
      p.y5 === null ? 320 : p.y5, p.y6 === null ? 320 : p.y6
    );
    tip.style.top = top / 320 * 100 + '%';
    tip.hidden = false;
  });
  wrap.addEventListener('mouseleave', hide);
})();
</script>
</body>
</html>
"""


def write_chart(csv_path: str, out_path: str, title: str = "A股波动率指数 VIX 走势") -> bool:
    """把 a_share_vix.csv 画成一张自包含 HTML 走势图，供每次运行后直接打开查看。"""
    df = pd.read_csv(csv_path)
    if "vix_csi1000" not in df.columns or "vix_csi300" not in df.columns:
        return False
    rows = []
    vix_cols = ["vix_csi1000", "vix_csi300", "vix_cyb", "vix_kcb"]
    has_p = "sentiment_p" in df.columns
    has_s = "sentiment_s" in df.columns
    for _, r in df.iterrows():
        vals = [float(r[c]) if c in df.columns and pd.notna(r[c]) else None for c in vix_cols]
        pval = float(r["sentiment_p"]) if has_p and pd.notna(r.get("sentiment_p")) else None
        sval = float(r["sentiment_s"]) if has_s and pd.notna(r.get("sentiment_s")) else None
        if all(v is None for v in vals) and pval is None and sval is None:
            continue
        rows.append((str(r["date"]), vals[0], vals[1], vals[2], vals[3], pval, sval))   # date, v1..v4, v5(P), v6(S)
    if not rows:
        return False

    n = len(rows)
    # 左轴范围仅由 VIX 四条决定；右轴 P 固定 0-100
    vvals = [v for row in rows for v in row[1:5] if v is not None]
    lo = max(0, math.floor((min(vvals) - 2) / 10) * 10) if vvals else 0
    hi = math.ceil((max(vvals) + 2) / 10) * 10 if vvals else 10
    L, R, T, B = 48, 690, 24, 256
    sx = lambda i: round(L + (R - L) * (i / (n - 1) if n > 1 else 0.5), 1)  # noqa: E731
    sy = lambda v: round(T + (hi - v) / (hi - lo) * (B - T), 1)             # 左轴：VIX
    syR = lambda v: round(T + (100 - v) / 100 * (B - T), 1)                  # 右轴：P 0-100

    step = 10 if hi - lo > 18 else 5
    grid = "".join(f'<line class="grid" x1="{L}" y1="{sy(v)}" x2="{R}" y2="{sy(v)}"/>'
                   for v in range(lo, hi + 1, step))
    ylabels = "".join(f'<text class="tick" x="{L - 8}" y="{sy(v) + 4}" text-anchor="end">{v}</text>'
                      for v in range(lo, hi + 1, step))
    y2labels = "".join(f'<text class="tick" x="{R + 8}" y="{syR(v) + 4}" text-anchor="start">{v}</text>'
                       for v in (0, 25, 50, 75, 100))
    if n <= 6:
        idxs = list(range(n))
    else:
        idxs = sorted({round(k * (n - 1) / 5) for k in range(6)})
    xlabels = []
    for i in idxs:
        anchor = "start" if i == 0 else "end" if i == n - 1 else "middle"
        x = L if i == 0 else R if i == n - 1 else sx(i)
        xlabels.append(f'<text class="tick" x="{x}" y="{B + 20}" text-anchor="{anchor}">{rows[i][0][5:]}</text>')

    # 折线按连续有值的段拆开，缺失值处留空而不是连直线；前 4 条走左轴，P 走右轴
    series = []
    for key, pos, syfn in ((1, "s1", sy), (2, "s2", sy), (3, "s3", sy),
                           (4, "s4", sy), (5, "s5", syR), (6, "s6", syR)):
        pts, dots = [], []
        for i, row in enumerate(rows):
            v = row[key]
            if v is None:
                if len(pts) > 1:
                    series.append(f'<polyline class="line {pos}" points="{" ".join(pts)}"/>')
                pts = []
                continue
            pts.append(f"{sx(i)},{syfn(v)}")
            dots.append(f'<circle class="pt {pos}" cx="{sx(i)}" cy="{syfn(v)}" r="2.2"/>')
        if len(pts) > 1:
            series.append(f'<polyline class="line {pos}" points="{" ".join(pts)}"/>')
        series.extend(dots)

    points = [{
        "date": row[0], "label": row[0][5:], "x": sx(i),
        "v1": row[1], "v2": row[2], "v3": row[3], "v4": row[4], "v5": row[5], "v6": row[6],
        "y1": sy(row[1]) if row[1] is not None else None,
        "y2": sy(row[2]) if row[2] is not None else None,
        "y3": sy(row[3]) if row[3] is not None else None,
        "y4": sy(row[4]) if row[4] is not None else None,
        "y5": syR(row[5]) if row[5] is not None else None,
        "y6": syR(row[6]) if row[6] is not None else None,
    } for i, row in enumerate(rows)]

    last = rows[-1]
    latest = f"最新 {last[0]}"
    for name, v in zip(["CSI1000", "CSI300", "CYB", "KCB"], last[1:5]):
        if v is not None:
            latest += f" · {name} {v:.2f}"
    if last[5] is not None:
        latest += f" · P {last[5]:.2f}"
    if last[6] is not None:
        latest += f" · S {last[6]:.2f}"
    else:
        # 融资融券 T+1 上午才披露，故当日 S 为空，标注 S 实际更新到哪天
        last_s = next((r[0] for r in reversed(rows) if r[6] is not None), None)
        if last_s:
            latest += f" · S 最新至 {last_s[5:]}（融资数据 T+1 披露）"
    latest += f" · 共 {n} 个交易日"

    html = (CHART_TPL
            .replace("__TITLE__", title)
            .replace("__LATEST__", latest)
            .replace("__GRID__", grid)
            .replace("__YLABELS__", ylabels)
            .replace("__Y2LABELS__", y2labels)
            .replace("__XLABELS__", "".join(xlabels))
            .replace("__SERIES__", "".join(series))
            .replace("__POINTS__", json.dumps(points, ensure_ascii=False)))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return True


def main(sentiment_only: bool = False):
    """sentiment_only=True 时只更新情绪指数并重绘图表。

    用途：融资余额要等 T+1 上午 9:15 之后才披露，早上补跑一次才能算出上一交易日的 S。
    此时盘前期权没有任何报价，绝不能往 a_share_vix.csv 写新行（会把上一交易日的值覆盖成空），
    所以这种模式既不抓期权、也不 upsert。
    """
    os.makedirs(DATA, exist_ok=True)
    now = dt.datetime.now(BJ)
    notes = []
    row = {"date": now.strftime("%Y-%m-%d"), "run_time_bj": now.strftime("%Y-%m-%d %H:%M")}

    if not sentiment_only:
        for product, label in [("mo", "vix_csi1000"), ("io", "vix_csi300")]:
            try:
                v, info = compute_index(product, now, notes)
            except Exception:  # noqa
                notes.append(f"{product} 计算出错: {traceback.format_exc(limit=1)}")
                v, info = None, {}
            row[label] = v
            for k, val in info.items():
                row[f"{label}_{k}"] = val

        for kind, underlying, label in ETF_INDEXES:
            try:
                v, info = compute_etf_index(kind, underlying, now, notes)
            except Exception:  # noqa
                notes.append(f"{underlying} 计算出错: {traceback.format_exc(limit=1)}")
                v, info = None, {}
            row[label] = v
            for k, val in info.items():
                row[f"{label}_{k}"] = val

    # 情绪价格参考分 P（中证全指 000985）：只用价格数据，每天可算
    # 完整情绪指数 S（6 因子）：P 的两个价格因子 + 广度/均线/尾部/资金，需要 tushare 全市场数据
    p_df = s_df = zzqa = None
    try:
        zzqa = fetch_zzqa_index(notes)
        # 用 000985 最新交易日作为本行日期：腾讯日线盘中含当天实时K线、盘前/非交易日只到上一交易日，
        # 因此它就是"这批数据所属的交易日"，可修正凌晨/盘前运行把上一交易日数据错记成运行当天的偏移
        if not zzqa.empty:
            trade_date = str(zzqa["date"].iloc[-1])
            if trade_date != row["date"]:
                notes.append(f"日期校正 {row['date']}→{trade_date}（按000985最新交易日）")
                row["date"] = trade_date
        p_df = compute_p_series(zzqa)
        row_date = row["date"]   # 已按 000985 最新交易日校正
        # P 精确匹配本行交易日，绝不借用前一交易日的值
        p_exact = p_df[p_df["date"].dt.strftime("%Y-%m-%d") == row_date]
        if not p_exact.empty:
            last = p_exact.iloc[-1]
            row["sentiment_p"] = round(float(last["sentiment_p"]), 2)
            row["sentiment_p_date"] = row_date
            row["sentiment_p_mom_q"] = round(float(last["q_momentum"]), 2)
            row["sentiment_p_downvol_q"] = round(float(last["q_downvol"]), 2)
        # S：回补式更新 market_factors（补缺失 daily + 回刷 margin），再算 6 因子
        update_market_factors(notes, zzqa=zzqa)
        mkt_path = os.path.join(DATA, "market_factors.csv")
        if os.path.exists(mkt_path):
            mkt = pd.read_csv(mkt_path)
            s_df = compute_s_series(zzqa, mkt)
            # S 也精确匹配本行交易日：当日融资数据未出时自然为空，T+1 再补（延后一个交易日）
            s_exact = s_df[s_df["date"].dt.strftime("%Y-%m-%d") == row_date]
            if not s_exact.empty:
                last = s_exact.iloc[-1]
                if pd.notna(last["sentiment_s"]):
                    row["sentiment_s"] = round(float(last["sentiment_s"]), 2)
                    for f in S_WEIGHTS:
                        row[f"sentiment_s_{f}_q"] = round(float(last[f"q_{f}"]), 2)
    except Exception:  # noqa
        notes.append(f"情绪P/S计算出错: {traceback.format_exc(limit=1)}")

    q = None
    if not sentiment_only:
        q = fetch_qvix(notes)
        if q is not None and not q.empty:
            q.to_csv(os.path.join(DATA, "qvix_history.csv"), index=False)
            last = q.iloc[-1]
            row["qvix_date"] = str(last["date"])
            for name in QVIX_COLS:
                if name in q.columns:
                    row[name] = None if pd.isna(last[name]) else round(float(last[name]), 2)

        # 定时任务漏跑会在图表里永久留下空缺的交易日，这里用 tushare 期权日线把最近缺口补上
        if zzqa is not None:
            backfill_missing_vix(notes, zzqa)

        row["notes"] = " | ".join(notes)
        upsert(os.path.join(DATA, "a_share_vix.csv"), row)
    if p_df is not None:
        try:
            _backfill_sentiment_p(p_df)
        except Exception as e:  # noqa
            print(f"情绪P历史回填失败: {e}", file=sys.stderr)
    if s_df is not None:
        try:
            _backfill_sentiment_s(s_df)
        except Exception as e:  # noqa
            print(f"情绪S历史回填失败: {e}", file=sys.stderr)
    if not sentiment_only:
        with open(os.path.join(DATA, "latest.json"), "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False, indent=2, default=str)
    try:
        write_chart(os.path.join(DATA, "a_share_vix.csv"), os.path.join(DATA, "vix_chart.html"))
    except Exception as e:  # noqa
        print(f"图表生成失败: {e}", file=sys.stderr)
    print(json.dumps(row, ensure_ascii=False, indent=2, default=str))

    if sentiment_only:
        return
    if row.get("vix_csi1000") is None and row.get("vix_csi300") is None and q is None:
        sys.exit("所有数据源都失败")


if __name__ == "__main__":
    main(sentiment_only="--sentiment-only" in sys.argv)
