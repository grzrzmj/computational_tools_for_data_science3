import gzip, json, time
from pathlib import Path
import requests

URL = "https://stream.wikimedia.org/v2/stream/recentchange"
HEADERS = {"Accept": "application/json",
           "User-Agent": "DTU-02807-wiki-abuse-project (s243056@student.dtu.dk)"}
RAW = Path("data/raw")
CHECKPOINT = RAW / ".checkpoint"
START = "2026-11-10T00:00:00Z"
END = "2026-11-17T17:59:59Z"
RAW.mkdir(parents=True, exist_ok=True)


def keep(ev):                                      
    if ev.get("wiki") != "enwiki":
        return False
    t = ev.get("type")
    if t in ("edit", "new"):
        return True
    return t == "log" and ev.get("log_type") == "block"   


def trim(ev):
    return {
        "event_id": ev["meta"]["id"],      
        "dt": ev["meta"]["dt"],           
        "type": ev.get("type"),            
        "namespace": ev.get("namespace"),
        "title": ev.get("title"),          
        "user": ev.get("user"),            
        "bot": ev.get("bot"),
        "minor": ev.get("minor"),
        "len_old": (ev.get("length") or {}).get("old"),
        "len_new": (ev.get("length") or {}).get("new"),
        "rev_old": (ev.get("revision") or {}).get("old"),  
        "rev_new": (ev.get("revision") or {}).get("new"),   
        "comment": ev.get("comment"),      
        "log_type": ev.get("log_type"),    
        "log_action": ev.get("log_action"),   
        "log_params": ev.get("log_params"),   
    }


def run():
    since = CHECKPOINT.read_text().strip() if CHECKPOINT.exists() else START
    print("Starting from", since)
    count, blocks, wait = 0, 0, 1
    current_day, out = None, None

    try:                                           
            try:
                with requests.get(URL, headers=HEADERS, params={"since": since},
                                  stream=True, timeout=(10, 120)) as r:
                    r.raise_for_status()
                    wait = 1
                    for line in r.iter_lines():
                        if not line:
                            continue
                        ev = json.loads(line)
                        if ev["meta"]["dt"] >= END:
                            print("\nReached", END, "- done.")
                            return
                        if not keep(ev):
                            continue
                        rec = trim(ev)

                        day = rec["dt"][:10]
                        if day != current_day:                         
                            if out:
                                out.close()
                            out = gzip.open(RAW / f"enwiki_rc_{day}.jsonl.gz", "at", encoding="utf-8")
                            current_day = day

                        out.write(json.dumps(rec) + "\n")
                        count += 1
                        if rec["log_type"] == "block":    
                            blocks += 1
                        since = rec["dt"]
                        if count % 500 == 0:
                            out.flush()
                            CHECKPOINT.write_text(since)
                            print(f"{count:,} events ({blocks:,} blocks), at {since}", end="\r")

            except (requests.RequestException, json.JSONDecodeError) as e:
                print(f"\nConnection lost ({e}), retrying in {wait}s")
                time.sleep(wait)
                wait = min(wait * 2, 300)
    except KeyboardInterrupt:
        pass
    finally:
        if out:
            out.close()
        CHECKPOINT.write_text(since)
        print(f"\nStopped. {count:,} events ({blocks:,} blocks) saved. Restart to continue from {since}.")


if __name__ == "__main__":
    run()