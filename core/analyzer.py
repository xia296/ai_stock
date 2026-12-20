from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time
from typing import Optional

import pandas as pd

from core.ak_fetcher import call_ak_compat, infer_market

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
TRADE_CAL_CACHE = Path("data/trade_dates.json")


@dataclass
class WatchlistAnomaly:
    symbol: str
    market: str
    latest_date: str
    net_main_1d: Optional[float]
    net_main_3d_sum: Optional[float]
    streak_dir: str
    reasons: list[str]

    def to_line(self) -> str:
        r = "、".join(self.reasons) if self.reasons else "常规波动"
        n1 = f"{self.net_main_1d:,.0f}" if self.net_main_1d is not None else "N/A"
        n3 = f"{self.net_main_3d_sum:,.0f}" if self.net_main_3d_sum is not None else "N/A"
        return f"- {self.symbol}({self.market}) [{self.latest_date}] 主力1日:{n1} / 3日累计:{n3} | {r}"


def _load_cached_trade_dates() -> Optional[dict]:
    if not TRADE_CAL_CACHE.exists():
        return None
    try:
        return json.loads(TRADE_CAL_CACHE.read_text(encoding="utf-8"))
    except Exception:
        return None


def _refresh_trade_dates() -> set[str]:
    raw, _ = call_ak_compat(["tool_trade_date_hist_sina"])
    if raw is None or raw.empty:
        raise ValueError("交易日历接口返回为空")
    col = "trade_date" if "trade_date" in raw.columns else raw.columns[0]
    dates = sorted({str(pd.to_datetime(v).strftime("%Y-%m-%d")) for v in raw[col].dropna()})
    try:
        TRADE_CAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
        TRADE_CAL_CACHE.write_text(
            json.dumps({"updated_at": datetime.now().strftime("%Y-%m-%d"), "dates": dates}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass
    return set(dates)


def is_a_share_trading_day(day: Optional[datetime] = None) -> tuple[bool, str]:
    if os.environ.get("FORCE_RUN", "").lower() in ("1", "true", "yes"):
        return True, "FORCE_RUN=true"

    d = day or datetime.now()
    day_str = d.strftime("%Y-%m-%d")
    if d.weekday() >= 5:
        return False, f"weekend({day_str})"

    cached = _load_cached_trade_dates()
    today_str = datetime.now().strftime("%Y-%m-%d")
    dates_set: Optional[set[str]] = None

    if cached and cached.get("updated_at") == today_str and isinstance(cached.get("dates"), list):
        dates_set = set(cached["dates"])
    else:
        try:
            dates_set = _refresh_trade_dates()
        except Exception as e:
            if cached and isinstance(cached.get("dates"), list):
                dates_set = set(cached["dates"])
            else:
                return True, f"calendar_fallback_weekday({e})"

    if day_str in dates_set:
        return True, f"calendar_hit({day_str})"
    return False, f"holiday_or_closed({day_str})"


def _pick_main_net_col(df: pd.DataFrame) -> Optional[str]:
    for col in ("主力净额-净额", "主力净流入-净额", "主力净额", "主力净流入", "main_net_inflow"):
        if col in df.columns:
            return col
    for col in df.columns:
        if "主力" in col and ("净额" in col or "净流入" in col):
            return col
    return None


def check_watchlist_anomalies(
    symbols: list[str],
    threshold_yuan: float = 50_000_000.0,
) -> tuple[list[WatchlistAnomaly], list[str]]:
    anomalies: list[WatchlistAnomaly] = []
    errors: list[str] = []

    for raw_sym in symbols:
        symbol = raw_sym.strip()
        if not (len(symbol) == 6 and symbol.isdigit()):
            continue
        market = infer_market(symbol)
        try:
            df, _ = call_ak_compat(
                ["stock_fund_flow_individual_hist_em", "stock_individual_fund_flow"],
                stock=symbol,
                market=market,
            )
            if df is None or df.empty:
                errors.append(f"{symbol}: 资金流为空")
                continue

            work = df.copy()
            date_col = next((c for c in ("日期", "date", "时间") if c in work.columns), None)
            if date_col:
                work[date_col] = pd.to_datetime(work[date_col])
                work = work.sort_values(date_col, ascending=True)
                latest_date = work[date_col].iloc[-1].strftime("%Y-%m-%d")
            else:
                latest_date = datetime.now().strftime("%Y-%m-%d")

            tail = work.tail(5)
            net_col = _pick_main_net_col(tail)
            if not net_col:
                errors.append(f"{symbol}: 未匹配主力净额列")
                continue

            series = pd.to_numeric(tail[net_col], errors="coerce").dropna()
            if series.empty:
                continue

            net_1d = float(series.iloc[-1])
            last3 = series.tail(3)
            net_3d = float(last3.sum())

            reasons: list[str] = []
            streak_dir = "flat"
            if len(last3) == 3 and (last3 < 0).all():
                streak_dir = "outflow"
                reasons.append("连续3日主力净流出")
            elif len(last3) == 3 and (last3 > 0).all():
                streak_dir = "inflow"
                reasons.append("连续3日主力净流入")

            if abs(net_1d) >= threshold_yuan:
                reasons.append("单日主力大幅净流出" if net_1d < 0 else "单日主力大幅净流入")

            if reasons:
                anomalies.append(
                    WatchlistAnomaly(
                        symbol=symbol,
                        market=market,
                        latest_date=latest_date,
                        net_main_1d=net_1d,
                        net_main_3d_sum=net_3d,
                        streak_dir=streak_dir,
                        reasons=reasons,
                    )
                )
        except Exception as e:
            errors.append(f"{symbol}: {e}")

    return anomalies, errors


def rule_based_fallback(bundle, slot: str, anomalies: list[WatchlistAnomaly]) -> str:
    lines = [f"【规则兜底简报 · {slot}】"]
    if bundle.index_df is not None and not bundle.index_df.empty:
        closes = bundle.index_df["收盘"]
        last_close = float(closes.iloc[-1])
        prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else last_close
        chg = ((last_close - prev_close) / prev_close * 100) if prev_close else 0.0
        lines.append(f"- 上证指数参考收盘: {last_close:.2f}（较前日 {chg:+.2f}%）")
    if bundle.industry_df is not None and not bundle.industry_df.empty:
        top3 = bundle.industry_df.head(3)
        parts = [f"{r['名称']}({r['涨跌幅']}%)" for _, r in top3.iterrows()]
        lines.append(f"- 板块涨幅前3: {'、'.join(parts)}")
    if anomalies:
        lines.append("- 自选股异动线索:")
        lines.extend(a.to_line() for a in anomalies)
    return "\n".join(lines)


def generate_with_gemini_retry(
    prompt: str,
    api_key: str = "",
    model: str = DEFAULT_MODEL,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
    temperature: float = 0.5,
) -> tuple[str, str]:
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key or genai is None or genai_types is None:
        return "", "missing_key_or_sdk"

    timeout_ms = int(max(timeout_sec, 5.0) * 1000)
    last_err: Optional[Exception] = None

    for attempt in range(max_retries):
        client = None
        try:
            client = genai.Client(
                api_key=key,
                http_options=genai_types.HttpOptions(timeout=timeout_ms),
            )
            config = genai_types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=(
                    "你是严谨的 A 股盘面数据整理助手。只基于输入事实输出结构化观察与风险提示，"
                    "禁止给出买卖指令、目标价或涨停承诺。"
                ),
            )
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
            text = (resp.text or "").strip()
            if text:
                return text, "gemini"
            last_err = RuntimeError("模型返回空内容")
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if any(code in msg for code in ("401", "403", "api_key_invalid", "permission_denied")):
                break
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
        if attempt < max_retries - 1:
            time.sleep(min(2**attempt, 8))

    return f"（Gemini 调用失败，已降级：{last_err}）", "fallback_error"


def build_footer(bundle, tier: str, llm_mode: str, wl_errors: list[str]) -> str:
    src = ", ".join(f"{k}:{v}" for k, v in bundle.used_sources.items()) or "none"
    missing = ", ".join(bundle.missing_fields) if bundle.missing_fields else "无"
    tier_note = "完整版（内参）" if tier == "vip" else "脱敏简版（公开频道）"
    wl_note = f" | 自选异常:{len(wl_errors)}" if wl_errors else ""
    return (
        "\n---\n"
        f"版本: {tier_note} | 生成模式: {llm_mode} | 时间: {bundle.as_of}\n"
        f"数据源: {src} | 缺失维度: {missing}{wl_note}\n"
        "免责声明: 仅作盘面数据整理与结构化观察，不构成投资建议。"
    )


def sanitize_for_public(bundle, full_body: str, slot: str, llm_mode: str, wl_errors: list[str]) -> str:
    top_names = []
    if bundle.industry_df is not None and not bundle.industry_df.empty and "名称" in bundle.industry_df.columns:
        top_names = bundle.industry_df["名称"].head(3).astype(str).tolist()

    lines = [
        ln for ln in full_body.splitlines()
        if not ln.strip().startswith("|") and not re.match(r"^\s*[-:|]+\s*$", ln)
    ]
    cleaned = "\n".join(lines)
    for forbidden in ("打板", "狙击", "满仓", "梭哈", "买入", "卖出", "加仓", "减仓"):
        cleaned = cleaned.replace(forbidden, "关注/风控")

    sector_hint = "、".join(top_names) if top_names else "暂未披露"
    header = (
        f"【公开盘面摘要 · {slot}】\n"
        f"前排线索（脱敏）: {sector_hint}\n"
        "说明: 完整板块换手率、资金拆解与自选风控仅限内参群。\n\n"
    )
    return header + cleaned[:1200].strip() + build_footer(bundle, "public", llm_mode, wl_errors)
