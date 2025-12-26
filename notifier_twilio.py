# notifier_twilio.py
from twilio.rest import Client
import config

def _twilio_client():
    if not (getattr(config, "TWILIO_ACCOUNT_SID", None) and getattr(config, "TWILIO_AUTH_TOKEN", None)):
        raise RuntimeError("Twilio credentials not set in config.py")
    return Client(config.TWILIO_ACCOUNT_SID, config.TWILIO_AUTH_TOKEN)

def send_sms(body, to_number):
    """
    Send a text-only SMS to `to_number`. If SMS_ENABLED is False, print instead.
    """
    if not getattr(config, "SMS_ENABLED", False):
        print("[notifier] SMS disabled; would send to", to_number)
        print("----- SMS BODY START -----\n", body, "\n----- SMS BODY END -----")
        return None
    client = _twilio_client()
    msg = client.messages.create(body=body, from_=config.TWILIO_FROM, to=to_number)
    print(f"[notifier] SMS sent: sid={msg.sid} to={to_number}")
    return msg.sid
