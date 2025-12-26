# integration.py (patched)
import os
import shutil
import json
import time
import threading
import logging
from datetime import datetime
from typing import Dict

import config
from notifier_twilio import send_sms

# ---- logging setup ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

# ensure events folder exists
os.makedirs(config.EVENTS_DIR, exist_ok=True)
LOG_PATH = os.path.join(config.EVENTS_DIR, "events_log.txt")

# ---- rate limiting config (seconds) ----
NOTIFY_RATE_LIMIT_SECONDS = getattr(config, "NOTIFY_RATE_LIMIT_SECONDS", 30)

# in-memory record of last-send times per recipient
_last_sent_lock = threading.Lock()
_last_sent: Dict[str, float] = {}  # phone -> unix_timestamp

def _log_event(event: dict):
    """Append event JSON file and append JSON line to events_log.txt"""
    try:
        json_path = os.path.join(config.EVENTS_DIR, f"event_{event['ts_unix']}.json")
        with open(json_path, "w") as f:
            json.dump(event, f)
        with open(LOG_PATH, "a") as L:
            L.write(json.dumps(event) + "\n")
        logging.info("Logged event %s", json_path)
    except Exception:
        logging.exception("Failed to log event")

def _should_send_to(recipient: str) -> bool:
    """Return True if enough time has passed since last send to this recipient."""
    now = time.time()
    with _last_sent_lock:
        last = _last_sent.get(recipient, 0.0)
        if now - last >= NOTIFY_RATE_LIMIT_SECONDS:
            _last_sent[recipient] = now
            return True
        else:
            logging.info("Rate-limited: skipping SMS to %s (last sent %.1fs ago)", recipient, now - last)
            return False

def _notify_worker(event: dict, local_event_path: str):
    """
    Background worker that builds a text-only SMS body and sends to configured recipients.
    This runs in a separate thread (non-daemon).
    """
    try:
        body_lines = [
            f"ALERT: {event['type']}",
            f"Time: {event['ts_iso']}",
            f"Place: {getattr(config, 'LOCATION_NAME', config.PUBLIC_BASE_URL)}",
            f"Person: {event['person']}"
        ]
        if getattr(config, "PUBLIC_BASE_URL", None):
            body_lines.append(f"Dashboard: {config.PUBLIC_BASE_URL}")
        body = "\n".join(body_lines)

        recipients = getattr(config, "ALERT_TO", []) or []
        if not recipients:
            logging.info("No ALERT_TO recipients configured; skipping SMS sends.")
            return

        for to in recipients:
            try:
                if not _should_send_to(to):
                    continue
                send_sms(body, to)
                logging.info("send_sms invoked for %s", to)
            except Exception:
                logging.exception("send_sms failed for %s", to)
    except Exception:
        logging.exception("_notify_worker top-level exception")

def publish_event(event_type: str, local_image_path: str, person_name: str = "Unknown") -> str:
    """
    Called by detector:
      - copies the local_image_path into config.EVENTS_DIR with a safe filename
      - writes an event JSON and appends line to events_log.txt
      - spawns a non-daemon background thread to send text-only SMSs
    Returns final dest path (where the image lives for dashboard).
    """
    ts_unix = int(time.time())
    ts_iso = datetime.fromtimestamp(ts_unix).strftime("%Y-%m-%d %H:%M:%S")
    base = os.path.basename(local_image_path)
    safe_person = str(person_name).replace(" ", "_")
    dest_name = f"{ts_unix}__{event_type}__{safe_person}__{base}"
    dest_path = os.path.join(config.EVENTS_DIR, dest_name)

    try:
        shutil.copy2(local_image_path, dest_path)
    except Exception as e:
        logging.warning("copy2 failed (%s). Trying move...", e)
        try:
            shutil.move(local_image_path, dest_path)
        except Exception as ee:
            logging.exception("copy/move both failed; continuing with original path")
            dest_path = local_image_path

    event = {
        "ts_unix": ts_unix,
        "ts_iso": ts_iso,
        "type": event_type,
        "person": person_name,
        "file": os.path.basename(dest_path)
    }

    # immediate logging so dashboard / tail can see it
    _log_event(event)

    # start a non-daemon thread so Python waits for it on shutdown (avoids stderr stdout races)
    th = threading.Thread(target=_notify_worker, args=(event, dest_path), daemon=False)
    th.start()
    logging.info("Published event %s -> %s (notification thread started)", event_type, dest_path)
    return dest_path
