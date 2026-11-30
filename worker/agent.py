import argparse, json, time, platform, socket
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

def post(url, data):
    raw = json.dumps(data).encode("utf-8")
    req = Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))

def get_json(url):
    with urlopen(url, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))

def execute(kind, payload):
    if kind != "validate_metadata":
        raise ValueError("unsupported task kind: " + kind)
    required = ["sample_id", "duration_seconds", "has_audio", "has_video"]
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError("missing fields: " + ", ".join(missing))
    duration = float(payload["duration_seconds"])
    if duration <= 0:
        raise ValueError("duration_seconds must be positive")
    return {"sample_id": str(payload["sample_id"]), "duration_seconds": duration,
            "has_audio": bool(payload["has_audio"]), "has_video": bool(payload["has_video"]),
            "valid_for_next_stage": bool(payload["has_audio"] and payload["has_video"])}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--name", default=socket.gethostname())
    parser.add_argument("--poll", type=int, default=5)
    args = parser.parse_args()
    base = args.server.rstrip("/")
    info = post(base + "/workers/register",
                {"name": args.name, "capabilities": ["metadata-validation", "cpu", platform.system().lower()]})
    wid = info["worker_id"]
    print("Registered worker:", wid)
    last_heartbeat = 0
    while True:
        try:
            now = time.time()
            if now - last_heartbeat >= 20:
                post(f"{base}/workers/{wid}/heartbeat", {})
                last_heartbeat = now
            task = post(base + "/tasks/claim", {"worker_id": wid}).get("task")
            if not task:
                time.sleep(args.poll)
                continue
            tid = task["task_id"]
            try:
                result = execute(task["kind"], task["payload"])
                post(f"{base}/tasks/{tid}/complete", {"worker_id": wid, "result": result})
                print("Completed task", tid)
            except Exception as exc:
                post(f"{base}/tasks/{tid}/fail", {"worker_id": wid, "error": str(exc)})
                print("Task failed:", exc)
        except (URLError, HTTPError, TimeoutError, OSError) as exc:
            print("Connection error:", exc)
            time.sleep(max(args.poll, 10))

if __name__ == "__main__":
    main()
