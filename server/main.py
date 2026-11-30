import json, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from server.db import init_db, connect

HOST, PORT = "127.0.0.1", 8000

class Handler(BaseHTTPRequestHandler):
    def send_json(self, code, data):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def read_json(self):
        size = int(self.headers.get("Content-Length", "0"))
        if size > 2_000_000:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(size) or b"{}")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            return self.send_json(200, {"ok": True, "service": "avatar-studio-coordinator", "version": "0.1.1-termux"})
        if path == "/tasks":
            with connect() as c:
                rows = c.execute("SELECT task_id,kind,status,worker_id,error,created_at,updated_at FROM tasks ORDER BY task_id DESC LIMIT 200").fetchall()
            return self.send_json(200, [dict(r) for r in rows])
        if path == "/workers":
            with connect() as c:
                rows = c.execute("SELECT worker_id,name,capabilities,last_seen,status FROM workers ORDER BY last_seen DESC").fetchall()
            return self.send_json(200, [dict(r) for r in rows])
        return self.send_json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self.read_json()
            now = time.time()

            if path == "/workers/register":
                name = str(body.get("name", "worker")).strip()[:80]
                if not name:
                    return self.send_json(400, {"error": "name required"})
                wid = str(uuid.uuid4())
                with connect() as c:
                    c.execute("INSERT INTO workers(worker_id,name,capabilities,last_seen,status) VALUES(?,?,?,?,?)",
                              (wid, name, json.dumps(body.get("capabilities", [])), now, "online"))
                return self.send_json(200, {"worker_id": wid, "heartbeat_seconds": 20})

            if path.startswith("/workers/") and path.endswith("/heartbeat"):
                wid = path.split("/")[2]
                with connect() as c:
                    cur = c.execute("UPDATE workers SET last_seen=?,status='online' WHERE worker_id=?", (now, wid))
                return self.send_json(200 if cur.rowcount else 404, {"ok": bool(cur.rowcount)})

            if path == "/tasks":
                kind = str(body.get("kind", "")).strip()
                if not kind:
                    return self.send_json(400, {"error": "kind required"})
                with connect() as c:
                    cur = c.execute("INSERT INTO tasks(kind,payload,status,created_at,updated_at) VALUES(?,?,?,?,?)",
                                    (kind, json.dumps(body.get("payload", {})), "queued", now, now))
                    tid = cur.lastrowid
                return self.send_json(200, {"task_id": tid, "status": "queued"})

            if path == "/tasks/claim":
                wid = body.get("worker_id")
                with connect() as c:
                    if not c.execute("SELECT worker_id FROM workers WHERE worker_id=?", (wid,)).fetchone():
                        return self.send_json(404, {"error": "worker not registered"})
                    task = c.execute("SELECT * FROM tasks WHERE status='queued' ORDER BY task_id LIMIT 1").fetchone()
                    if not task:
                        return self.send_json(200, {"task": None})
                    cur = c.execute("UPDATE tasks SET status='running',worker_id=?,updated_at=? WHERE task_id=? AND status='queued'",
                                    (wid, now, task["task_id"]))
                    if not cur.rowcount:
                        return self.send_json(200, {"task": None})
                    return self.send_json(200, {"task": {"task_id": task["task_id"], "kind": task["kind"], "payload": json.loads(task["payload"])}})

            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[0] == "tasks" and parts[2] in ("complete", "fail"):
                tid, action = int(parts[1]), parts[2]
                if action == "complete":
                    with connect() as c:
                        cur = c.execute("UPDATE tasks SET status='completed',result=?,updated_at=? WHERE task_id=? AND worker_id=? AND status='running'",
                                        (json.dumps(body.get("result", {})), now, tid, body.get("worker_id")))
                else:
                    with connect() as c:
                        cur = c.execute("UPDATE tasks SET status='failed',error=?,updated_at=? WHERE task_id=? AND worker_id=? AND status='running'",
                                        (str(body.get("error", "unknown"))[:4000], now, tid, body.get("worker_id")))
                return self.send_json(200 if cur.rowcount else 409, {"ok": bool(cur.rowcount)})

            return self.send_json(404, {"error": "not found"})
        except Exception as exc:
            return self.send_json(400, {"error": str(exc)})

    def log_message(self, fmt, *args):
        print("[HTTP]", fmt % args)

if __name__ == "__main__":
    init_db()
    print(f"My AI Avatar Studio coordinator running at http://{HOST}:{PORT}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
