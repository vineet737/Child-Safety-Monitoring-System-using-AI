Major Project — Surveillance with SMS & Dashboard

Contents:
- detector.py        : main detection + alert saving (uses face_recognition + OpenCV)
- integration.py     : copies alert images to events/ and sends SMS via notifier
- notifier_twilio.py : Twilio SMS helper (configure config.py)
- dashboard.py       : Flask dashboard to view recent events (port 5000)
- config.py          : edit paths and Twilio creds
- start_all.sh       : simple launcher for testing
- detection.service  : example systemd unit for detector
- dashboard.service  : example systemd unit for dashboard
- faces/             : put teacher/student images here (one image per person)
- events/            : alert images and events_log.txt (auto-created)
- requirememts.txt   : for docker
- Dockerfile         : 