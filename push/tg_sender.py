from datetime import datetime
import hashlib
import json
import os
import sqlite3
import time
from typing import Optional
import urllib.error
import urllib.request


def build_dedup_key(channel: str, slot: str, trade_date: str, content_digest: str) -> str:
    raw = f"{channel}:{slot}:{trade_date}:{content_digest}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_telegram_message(text: str, limit: int = 3800) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks, buf = [], ""
    for line in text.splitlines(keepends=True):
        if len(buf) + len(line) > limit:
            if buf:
                chunks.append(buf.rstrip())
                buf = ""
            while len(line) > limit:
                chunks.append(line[:limit])
                line = line[limit:]
        buf += line
    if buf.strip():
        chunks.append(buf.rstrip())
    return chunks


class TelegramPushLedger:
    def __init__(self, db_path: str = "data/tg_push.sqlite3"):
        self.db_path = db_path
        self._memory_sent: set[str] = set()
        self._db_enabled = True
        self._init_db()

    def _init_db(self):
        try:
            parent = os.path.dirname(self.db_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with sqlite3.connect(self.db_path, timeout=5) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS push_log (
                        dedup_key TEXT PRIMARY KEY,
                        chat_id TEXT NOT NULL,
                        slot TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
        except Exception:
            self._db_enabled = False

    def already_sent(self, dedup_key: str) -> bool:
        if dedup_key in self._memory_sent:
            return True
        if not self._db_enabled:
            return False
        try:
            with sqlite3.connect(self.db_path, timeout=5) as conn:
                row = conn.execute(
                    "SELECT 1 FROM push_log WHERE dedup_key = ? AND status = 'sent'",
                    (dedup_key,),
                ).fetchone()
                return row is not None
        except Exception:
            self._db_enabled = False
            return False

    def mark(self, dedup_key: str, chat_id: str, slot: str, status: str):
        if status == "sent":
            self._memory_sent.add(dedup_key)
        if not self._db_enabled:
            return
        try:
            with sqlite3.connect(self.db_path, timeout=5) as conn:
                conn.execute(
                    """
                    INSERT INTO push_log (dedup_key, chat_id, slot, status, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(dedup_key) DO UPDATE SET status = excluded.status
                    """,
                    (dedup_key, chat_id, slot, status, datetime.now().isoformat()),
                )
        except Exception:
            self._db_enabled = False


class TelegramPusher:
    def __init__(self, bot_token: str, ledger: TelegramPushLedger, max_retries: int = 4):
        self.bot_token = bot_token
        self.ledger = ledger
        self.max_retries = max_retries
        self.api_base = f"https://api.telegram.org/bot{bot_token}"

    def _post_chunk(self, chat_id: str, text: str, parse_mode: Optional[str] = None):
        payload = {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
        if parse_mode:
            payload["parse_mode"] = parse_mode
        data = json.dumps(payload).encode("utf-8")

        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                f"{self.api_base}/sendMessage",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")
                if e.code == 429:
                    retry_after = 5
                    try:
                        retry_after = int(json.loads(body).get("parameters", {}).get("retry_after", 5))
                    except Exception:
                        pass
                    time.sleep(retry_after + 1)
                    continue
                if e.code in (500, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                raise RuntimeError(f"Telegram HTTP {e.code}: {body}") from e
            except Exception:
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                raise

    def send_report_idempotent(
        self,
        chat_id: str,
        slot: str,
        trade_date: str,
        report_text: str,
        digest: str,
        parse_mode: Optional[str] = None,
    ) -> str:
        key = build_dedup_key(chat_id, slot, trade_date, digest)
        if self.ledger.already_sent(key):
            return "skipped_duplicate"

        chunks = split_telegram_message(report_text)
        total = len(chunks)
        try:
            for idx, chunk in enumerate(chunks, start=1):
                prefix = f"[{slot} {idx}/{total}]\n" if total > 1 else ""
                self._post_chunk(chat_id, prefix + chunk, parse_mode=parse_mode)
                if total > 1:
                    time.sleep(0.4)
            self.ledger.mark(key, chat_id, slot, "sent")
            return "sent"
        except Exception:
            self.ledger.mark(key, chat_id, slot, "failed")
            raise
