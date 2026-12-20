from dataclasses import dataclass, field
from datetime import datetime
import time
from typing import Callable, Optional

import akshare as ak
import pandas as pd


@dataclass
class FetchBundle:
    as_of: str
    index_df: Optional[pd.DataFrame] = None
    industry_df: Optional[pd.DataFrame] = None
    used_sources: dict[str, str] = field(default_factory=dict)
    missing_fields: list[str] = field(default_factory=list)
    logs: list[tuple[str, str]] = field(default_factory=list)

    @property
    def is_degraded(self) -> bool:
        return bool(self.missing_fields) or self.index_df is None or self.industry_df is None


def infer_market(symbol: str) -> str:
    if symbol.startswith(("6", "9")):
        return "sh"
    if symbol.startswith(("0", "2", "3")):
        return "sz"
    return "bj"


def call_ak_compat(names: list[str], **kwargs):
    last_exc = None
    found_any = False

    for name in names:
        fn = getattr(ak, name, None)
        if fn is None:
            continue
        found_any = True
        try:
            return fn(**kwargs), name
        except TypeError as e:
            last_exc = e
            fallback_kwargs = dict(kwargs)
            if "symbol" in fallback_kwargs and "stock" not in fallback_kwargs:
                val = fallback_kwargs.pop("symbol")
                for alt_key in ("stock", "index"):
                    try:
                        return fn(**{**fallback_kwargs, alt_key: val}), name
                    except TypeError as e2:
                        last_exc = e2
            if not kwargs:
                try:
                    return fn(), name
                except Exception as e3:
                    last_exc = e3
        except Exception as e:
            last_exc = e

    if not found_any:
        raise AttributeError(f"未找到候选接口: {names}")
    raise RuntimeError(f"接口 {names} 调用失败: {last_exc}")


def normalize_index_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    date_col = next((c for c in ("日期", "date", "时间") if c in out.columns), None)
    if date_col:
        out[date_col] = pd.to_datetime(out[date_col])
        out.sort_values(date_col, ascending=True, inplace=True)
        out.set_index(date_col, inplace=True)

    rename_map = {
        "close": "收盘",
        "最新价": "收盘",
        "volume": "成交量",
        "成交额": "成交量",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})
    if "收盘" not in out.columns:
        raise KeyError(f"缺少收盘价列: {list(out.columns)}")
    if "成交量" not in out.columns:
        out["成交量"] = 0
    return out[["收盘", "成交量"]].tail(90)


def normalize_industry_df(df: pd.DataFrame) -> pd.DataFrame:
    alias_map = {
        "名称": ["名称", "板块名称", "行业", "name"],
        "涨跌幅": ["涨跌幅", "涨跌幅(%)", "pct_chg"],
        "总市值": ["总市值", "总市值(亿)", "market_cap"],
        "换手率": ["换手率", "换手率(%)", "turnover"],
    }
    selected = {}
    for target, candidates in alias_map.items():
        matched = next((c for c in candidates if c in df.columns), None)
        if matched is None:
            raise KeyError(f"缺少 {target} 列: {list(df.columns)}")
        selected[target] = df[matched]

    norm = pd.DataFrame(selected)
    norm["涨跌幅"] = pd.to_numeric(norm["涨跌幅"], errors="coerce")
    return (
        norm.dropna(subset=["涨跌幅"])
        .sort_values("涨跌幅", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )


def fetch_market_bundle(sleep_fn: Callable[[float], None] = time.sleep) -> FetchBundle:
    now = datetime.now()
    bundle = FetchBundle(as_of=now.strftime("%Y-%m-%d %H:%M:%S"))
    today = now.strftime("%Y%m%d")
    start_date = (now - pd.Timedelta(days=90)).strftime("%Y%m%d")

    try:
        raw, api_name = call_ak_compat(
            ["index_zh_hist_em", "index_zh_a_hist"],
            symbol="000001",
            period="daily",
            start_date=start_date,
            end_date=today,
        )
        bundle.index_df = normalize_index_df(raw)
        bundle.used_sources["index"] = api_name
    except Exception as e_em:
        bundle.logs.append(("warning", f"指数主源异常: {e_em}"))
        try:
            sleep_fn(0.5)
            raw, api_name = call_ak_compat(
                ["index_zh_daily_sina", "stock_zh_index_daily"],
                symbol="sh000001",
            )
            bundle.index_df = normalize_index_df(raw)
            bundle.used_sources["index"] = api_name
        except Exception as e_sina:
            bundle.missing_fields.append("index_df")
            bundle.logs.append(("error", f"指数双源失败: {e_sina}"))

    for attempt in range(3):
        try:
            raw, api_name = call_ak_compat(
                ["stock_board_industry_spot_em", "stock_board_industry_summary_ths"]
            )
            bundle.industry_df = normalize_industry_df(raw)
            bundle.used_sources["industry"] = api_name
            break
        except Exception as e:
            if attempt == 2:
                bundle.missing_fields.append("industry_df")
                bundle.logs.append(("warning", f"板块抓取失败: {e}"))
            sleep_fn(0.5)

    return bundle
