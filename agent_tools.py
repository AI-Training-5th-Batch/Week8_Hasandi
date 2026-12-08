"""agent_tools.py - the tools the Week 8 agent is allowed to call (given, do not edit).

Every tool is a plain Python function. TOOL_SPECS describes each one: what it does,
its arguments, and whether it only READS data or WRITES (changes the world).
Write tools are the dangerous ones: opening a ticket dispatches an engineer.

Everything runs locally: pandas for the plant data, TF-IDF for the manual search.
No model downloads, no API keys.
"""

import os, re, glob, itertools
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = os.path.dirname(os.path.abspath(__file__))
INSPECT, STOP, OVERHEAT = 4.5, 6.0, 70.0

SENSORS = pd.read_csv(os.path.join(HERE, "data", "sensors.csv")).set_index("machine_id")
HISTORY = pd.read_csv(os.path.join(HERE, "data", "machine_vibration.csv"), parse_dates=["date"])
LATEST = HISTORY.sort_values("date").groupby("machine_id").vibration.last()
NAMES = SENSORS.machine_name.to_dict()                    # "M-07" -> "Press Eta"
ID_RE = re.compile(r"^M-0[1-8]$")


def resolve_machine(text):
    """Find a machine id in free text: 'M-07', 'm07', or a name like 'Press Eta'."""
    m = re.search(r"\bm-?0?([1-8])\b", text, flags=re.I)
    if m:
        return f"M-0{m.group(1)}"
    low = text.lower()
    for mid, name in NAMES.items():
        if name.lower() in low or name.split()[-1].lower() in low.split():
            return mid
    return None


def _status(vib, temp):
    s = "STOP" if vib >= STOP else "INSPECT" if vib >= INSPECT else "OK"
    return s + (" + OVERHEAT" if temp >= OVERHEAT else "")


# ---------------------------------------------------------------- read tools
def get_machine_status(machine_id):
    """Latest vibration, temperature and status for one machine."""
    row = SENSORS.loc[machine_id]
    vib = float(LATEST[machine_id])
    return {"machine_id": machine_id, "name": row.machine_name, "line": row.line,
            "vibration": round(vib, 2), "temp_c": float(row.temp_c),
            "age_years": int(row.age_years), "status": _status(vib, row.temp_c)}


def list_fleet():
    """Status of all eight machines, worst vibration first."""
    rows = [get_machine_status(m) for m in SENSORS.index]
    return sorted(rows, key=lambda r: -r["vibration"])


def forecast_days_to_stop(machine_id, window=90, horizon=365):
    """Days until vibration reaches the 6.0 stop line, from a linear trend over the
    last `window` days. None means no crossing within `horizon` days."""
    s = HISTORY[HISTORY.machine_id == machine_id].sort_values("date").vibration.values[-window:]
    t = np.arange(len(s))
    slope, intercept = np.polyfit(t, s, 1)
    now = intercept + slope * t[-1]
    days = None if slope <= 1e-4 else max(0, int(np.ceil((STOP - now) / slope)))
    if days is not None and days > horizon:
        days = None
    return {"machine_id": machine_id, "trend_per_week": round(float(slope) * 7, 3),
            "fitted_now": round(float(now), 2), "days_to_stop": days}


_DOCS, _SRC = [], []
for _p in sorted(glob.glob(os.path.join(HERE, "corpus", "*.txt"))):
    for _para in open(_p, encoding="utf-8").read().split("\n\n"):
        if len(_para.split()) >= 6:
            _DOCS.append(_para.strip()); _SRC.append(os.path.basename(_p))
_VEC = TfidfVectorizer(stop_words="english").fit(_DOCS)
_MAT = _VEC.transform(_DOCS)


def search_manual(query, k=3):
    """Top-k handbook passages for a query, with source file and score."""
    sims = (_MAT @ _VEC.transform([query]).T).toarray().ravel()
    top = np.argsort(-sims)[:k]
    return [{"text": _DOCS[i], "source": _SRC[i], "score": round(float(sims[i]), 3)} for i in top]


# --------------------------------------------------------------- write tools
TICKETS = []
_ids = itertools.count(1)


def open_ticket(machine_id, priority, reason):
    """WRITE: open a maintenance ticket. This dispatches an engineer."""
    t = {"ticket_id": f"T-{next(_ids):04d}", "machine_id": machine_id,
         "priority": priority, "reason": reason}
    TICKETS.append(t)
    return t


def reset_tickets():
    global _ids
    TICKETS.clear(); _ids = itertools.count(1)


# ------------------------------------------------------------- the registry
TOOL_SPECS = {
    "get_machine_status": {"fn": get_machine_status, "kind": "read",
                           "args": {"machine_id": "machine_id"},
                           "description": "Latest vibration, temperature and status for one machine."},
    "list_fleet": {"fn": list_fleet, "kind": "read", "args": {},
                   "description": "Status of every machine, worst first."},
    "forecast_days_to_stop": {"fn": forecast_days_to_stop, "kind": "read",
                              "args": {"machine_id": "machine_id"},
                              "description": "Days until a machine reaches the 6.0 mm/s stop line."},
    "search_manual": {"fn": search_manual, "kind": "read", "args": {"query": "text"},
                      "description": "Search the maintenance handbook."},
    "open_ticket": {"fn": open_ticket, "kind": "write",
                    "args": {"machine_id": "machine_id", "priority": ["low", "medium", "high"],
                             "reason": "text"},
                    "description": "Open a maintenance ticket (dispatches an engineer)."},
}
