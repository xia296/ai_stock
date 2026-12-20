import argparse
from datetime import datetime
import hashlib
import os

from core.ak_fetcher import fetch_market_bundle
from core.analyzer import (
    build_footer,
    check_watchlist_anomalies,
    generate_with_gemini_retry,
    is_a_share_trading_day,
    rule_based_fallback,
    sanitize_for_public,
)
from push.tg_sender import TelegramPushLedger, TelegramPusher


def run_slot(slot: str):
    now = datetime.now()
    is_trading, reason = is_a_share_trading_day(now)
    if not is_trading:
        print(f"[SKIP] {now:%Y-%m-%d} 非交易日 ({reason})")
        return

    token = os.environ["TG_BOT_TOKEN"].strip()
    vip_chat_id = os.environ["TG_VIP_CHAT_ID"].strip()
    public_chat_id = os.environ.get("TG_PUBLIC_CHAT_ID", "").strip()
    admin_chat_id = os.environ.get("TG_ADMIN_CHAT_ID", "").strip()
    watchlist = [s.strip() for s in os.environ.get("STOCK_WATCHLIST", "").split(",") if s.strip()]
    threshold_yuan = float(os.environ.get("WATCHLIST_NET_THRESHOLD", "50000000"))

    ledger = TelegramPushLedger()
    pusher = TelegramPusher(token, ledger)

    bundle = fetch_market_bundle()
    anomalies, wl_errors = check_watchlist_anomalies(watchlist, threshold_yuan=threshold_yuan)
    trade_date = now.strftime("%Y-%m-%d")

    if bundle.industry_df is None or bundle.industry_df.empty:
        body = rule_based_fallback(bundle, slot, anomalies)
        llm_mode = "fallback_no_data"
    else:
        table_txt = bundle.industry_df.head(10).to_string(index=False)
        wl_txt = "\n".join(a.to_line() for a in anomalies) if anomalies else "无显著异动"
        prompt = (
            f"交易时段: {slot}\n"
            f"行业板块涨幅前10:\n{table_txt}\n\n"
            f"自选股资金流异动:\n{wl_txt}\n"
            f"请输出结构化盘面观察、资金承接线索与风控关注点。"
        )
        llm_text, llm_mode = generate_with_gemini_retry(prompt)
        if llm_mode != "gemini":
            body = rule_based_fallback(bundle, slot, anomalies)
        else:
            body = llm_text
            if anomalies:
                body += "\n\n【自选股资金流异动】\n" + "\n".join(a.to_line() for a in anomalies)

    vip_report = body + build_footer(bundle, tier="vip", llm_mode=llm_mode, wl_errors=wl_errors)
    vip_digest = hashlib.md5(vip_report.encode("utf-8")).hexdigest()[:12]
    vip_status = pusher.send_report_idempotent(vip_chat_id, f"{slot}_vip", trade_date, vip_report, vip_digest)
    print(f"[OK] vip slot={slot} mode={llm_mode} status={vip_status} anomalies={len(anomalies)}")

    if public_chat_id:
        pub_report = sanitize_for_public(bundle, body, slot, llm_mode, wl_errors)
        pub_digest = hashlib.md5(pub_report.encode("utf-8")).hexdigest()[:12]
        pub_status = pusher.send_report_idempotent(public_chat_id, f"{slot}_public", trade_date, pub_report, pub_digest)
        print(f"[OK] public slot={slot} status={pub_status}")

    if admin_chat_id and (bundle.is_degraded or llm_mode != "gemini" or wl_errors):
        alert_msg = (
            f"⚠️ 运行告警 ({slot} / {reason})\n"
            f"llm_mode={llm_mode}, missing={bundle.missing_fields}, wl_errors={wl_errors}"
        )
        alert_digest = hashlib.md5(f"{slot}:{trade_date}:{llm_mode}:{len(wl_errors)}".encode("utf-8")).hexdigest()[:12]
        pusher.send_report_idempotent(admin_chat_id, f"{slot}_alert", trade_date, alert_msg, alert_digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot", choices=["pre_open", "midday", "close"], default="close")
    args = parser.parse_args()
    run_slot(args.slot)
