"""
export.py — turn a recorded flight into one HTML file that replays itself.

No server, no Python, nothing to install: open the file or send it to someone.

    python -m flatsat.export results/flatsat/campaign_tiered.jsonl
    python -m flatsat.export results/flatsat/campaign_tiered.jsonl --out results/replay.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DASHBOARD = Path(__file__).with_name("dashboard.html")
SLOT = "/*REPLAY_DATA*/null/*END*/"


def load_flight(path: Path) -> dict:
    meta, ticks, summary = {}, [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if "meta" in record:
            meta = record["meta"]
        elif "summary" in record:
            summary = record["summary"]
        else:
            ticks.append(record)
    meta["summary"] = summary
    return {"meta": meta, "ticks": ticks}


def replay_html(flight: dict) -> str:
    # "</" can't appear inside a <script> block, and the LLM's text might contain it.
    data = json.dumps(flight, separators=(",", ":")).replace("</", "<\\/")
    return DASHBOARD.read_text(encoding="utf-8").replace(SLOT, data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("flight", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.flight.with_suffix(".html")
    out.write_text(replay_html(load_flight(args.flight)), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
