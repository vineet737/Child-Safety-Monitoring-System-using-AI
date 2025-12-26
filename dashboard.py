# dashboard.py
import os
import time
import json
from flask import Flask, send_from_directory, jsonify, render_template_string, Response
import config

app = Flask(__name__, static_folder=None)
EVENTS_DIR = config.EVENTS_DIR
os.makedirs(EVENTS_DIR, exist_ok=True)

INDEX_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Monitoring Dashboard</title>
  <style>
    body{font-family:Arial;padding:12px}
    .event{border:1px solid #ddd;padding:8px;margin:8px 0;display:flex;gap:8px;align-items:center}
    img{max-width:160px;max-height:120px}
    .meta{font-size:14px}
    #events{max-width:900px}
  </style>
</head>
<body>
<h2>Live Monitoring Dashboard</h2>
<div id="events"></div>
<script>
const eventsDiv = document.getElementById('events');
function addEvent(ev){
  const d = document.createElement('div'); d.className='event';
  const img = document.createElement('img'); img.src = '/events/'+ev.file;
  const meta = document.createElement('div'); meta.className='meta';
  meta.innerHTML = `<b>${ev.type}</b><br>${ev.ts_iso}<br>Person: ${ev.person}`;
  d.appendChild(img); d.appendChild(meta);
  eventsDiv.insertBefore(d, eventsDiv.firstChild);
}
fetch('/api/events').then(r=>r.json()).then(arr=>{ arr.reverse().forEach(addEvent); });
const sse = new EventSource('/stream');
sse.onmessage = function(e){
  try{
    const ev = JSON.parse(e.data);
    addEvent(ev);
  }catch(err){ console.log(err) }
};
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(INDEX_HTML)

@app.route('/events/<path:fn>')
def event_image(fn):
    return send_from_directory(EVENTS_DIR, fn)

@app.route('/api/events')
def api_events():
    files = [f for f in os.listdir(EVENTS_DIR) if f.endswith('.json')]
    events = []
    for f in files:
        try:
            with open(os.path.join(EVENTS_DIR, f),'r') as fh:
                events.append(json.load(fh))
        except:
            pass
    events.sort(key=lambda e: e.get('ts_unix',0), reverse=True)
    return jsonify(events[:100])

def event_stream():
    log_path = os.path.join(EVENTS_DIR, "events_log.txt")
    last_size = 0
    if os.path.exists(log_path):
        last_size = os.path.getsize(log_path)
    while True:
        if os.path.exists(log_path):
            size = os.path.getsize(log_path)
            if size > last_size:
                with open(log_path, 'r') as f:
                    f.seek(last_size)
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            ev = json.loads(line)
                            yield f"data: {json.dumps(ev)}\n\n"
                        except:
                            pass
                last_size = size
        time.sleep(1)

@app.route('/stream')
def stream():
    return Response(event_stream(), mimetype='text/event-stream')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
