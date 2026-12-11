# -*- coding: utf-8 -*-
"""一次性回填工具：生成 data/market_factors.csv 与 data/daily_recent.csv。

数据源：
  - 广度(breadth)/均线(ma20)/尾部(tail5)/成交额：本地 a_share.db 的 daily_kline 表
  - 融资融券(margin)：tushare（pro.margin）

仅本地手动跑一次；之后每日由 run_daily.update_market_factors 增量维护。
a_share.db 来自 stock_skill 项目，不进本仓库；可用 --db 指定路径。
复用 run_daily 的 token / 网关 / 沪深 A 股过滤口径，保证与每日增量一致。
"""
import argparse
import os
import sqlite3
import sys
import time

import pandas as pd

# 复用 run_daily 的常量与函数，避免口径漂移
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_daily import MF_COLS, _is_a_share, get_tushare_pro  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
DEFAULT_DB = r"D:\project\stock_skill\.claude\skills\a-share-trading\a_share.db"


def build_market_factors(db_path: str, start_date: str = "20210101",
                         margin_start: str = "20230101") -> pd.DataFrame:
    """从 a_share.db 聚合广度/均线/尾部/成交额，tushare 补 margin，返回 market_factors。"""
    t0 = time.time()
    c = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        f"SELECT code, trade_date, close, pct_chg, amount FROM daily_kline "
        f"WHERE trade_date >= '{start_date}'", c)
    c.close()
    print(f"[1] 读 db: {len(df)} 行, 耗时 {time.time()-t0:.1f}s")

    df = df[df["code"].map(_is_a_share)].copy()
    for col in ("close", "pct_chg", "amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["close", "pct_chg"])
    print(f"[2] 过滤沪深A股后: {len(df)} 行, {df['trade_date'].nunique()} 个交易日")

    df["is_up"] = (df["pct_chg"] > 0.005).astype(int)
    df["is_down"] = (df["pct_chg"] < -0.005).astype(int)
    df["is_flat"] = ((df["pct_chg"] >= -0.005) & (df["pct_chg"] <= 0.005)).astype(int)
    df["is_drop5"] = (df["pct_chg"] <= -5).astype(int)
    df = df.sort_values(["code", "trade_date"])
    df["ma20"] = df.groupby("code")["close"].transform(
        lambda s: s.rolling(20, min_periods=20).mean())
    df["above_ma20"] = (df["close"] > df["ma20"]).astype(int)
    df["has_ma20"] = df["ma20"].notna().astype(int)

    agg = df.groupby("trade_date").agg(
        n_up=("is_up", "sum"), n_down=("is_down", "sum"), n_flat=("is_flat", "sum"),
        n_traded=("code", "count"), n_drop5=("is_drop5", "sum"),
        n_above_ma20=("above_ma20", "sum"), n_ma20=("has_ma20", "sum"),
        amount_yuan=("amount", "sum"),  # db 的 amount 单位已是元
    ).reset_index()
    print(f"[3] 广度/均线/尾部聚合: {len(agg)} 天, 耗时 {time.time()-t0:.1f}s")

    # margin：tushare 拉历史，汇总沪深（剔北交所 BSE）
    pro = get_tushare_pro()
    end_date = str(agg["trade_date"].max())
    m = pro.margin(start_date=margin_start, end_date=end_date)
    if m is not None and not m.empty:
        m = m[m["exchange_id"].isin(["SSE", "SZSE"])]
        mg = m.groupby("trade_date").agg(
            margin_buy=("rzmre", "sum"), margin_repay=("rzche", "sum")).reset_index()
        print(f"[4] margin: {len(mg)} 天 ({mg['trade_date'].min()}~{mg['trade_date'].max()})")
    else:
        mg = pd.DataFrame(columns=["trade_date", "margin_buy", "margin_repay"])
        print("[4] margin: 无数据")

    out = agg.merge(mg, on="trade_date", how="left")
    out["date"] = pd.to_datetime(out["trade_date"]).dt.strftime("%Y-%m-%d")

    # 用 tushare 修正最近 15 个交易日的 amount（db 最新数据可能抓取不全）
    print("[5] tushare 修正最近 15 天 amount...")
    for d in out["date"].tail(15).tolist():
        ds = d.replace("-", "")
        try:
            tdf = pro.daily(trade_date=ds)
            tdf = tdf[tdf["ts_code"].map(_is_a_share)]
            amt = pd.to_numeric(tdf["amount"], errors="coerce").sum() * 1000  # 千元 -> 元
            out.loc[out["date"] == d, "amount_yuan"] = amt
        except Exception as e:  # noqa
            print(f"  {d} 拉取失败: {e}")

    return out[MF_COLS].sort_values("date").reset_index(drop=True)


def build_daily_recent(db_path: str, days: int = 35) -> pd.DataFrame:
    """导出最近 days 个交易日逐股 close/pct_chg，供增量算 ma20。"""
    c = sqlite3.connect(db_path)
    dates = [r[0] for r in c.execute(
        "SELECT DISTINCT trade_date FROM daily_kline ORDER BY trade_date DESC LIMIT ?",
        (days,)).fetchall()]
    ph = ",".join("?" * len(dates))
    df = pd.read_sql_query(
        f"SELECT code AS ts_code, trade_date, close, pct_chg FROM daily_kline "
        f"WHERE trade_date IN ({ph})", c, params=dates)
    c.close()
    df = df[df["ts_code"].map(_is_a_share)].copy()
    df["date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
    df = df[["date", "ts_code", "close", "pct_chg"]].dropna(subset=["close", "pct_chg"])
    return df.drop_duplicates(["date", "ts_code"]).sort_values(["ts_code", "date"])


def main():
    ap = argparse.ArgumentParser(description="回填 market_factors.csv / daily_recent.csv")
    ap.add_argument("--db", default=DEFAULT_DB, help="a_share.db 路径")
    ap.add_argument("--out", default=DATA, help="输出目录（默认 data/）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    mf = build_market_factors(args.db)
    mf_path = os.path.join(args.out, "market_factors.csv")
    mf.to_csv(mf_path, index=False)
    print(f"[6] 已写入 {mf_path}: {len(mf)} 行")
    print(mf.tail(6).to_string(index=False))

    dr = build_daily_recent(args.db)
    dr_path = os.path.join(args.out, "daily_recent.csv")
    dr.to_csv(dr_path, index=False)
    print(f"[7] 已写入 {dr_path}: {len(dr)} 行, {dr['date'].nunique()} 天 "
          f"({dr['date'].min()}~{dr['date'].max()})")


if __name__ == "__main__":
    main()
