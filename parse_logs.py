#!/usr/bin/env python3
"""Template-based log parser: raw lines -> per-session event-ID sequences."""
import collections
import re
import pandas as pd

LINE = re.compile(r"^(\S+) (INFO|DEBUG|WARN|ERROR) \[(sess-\d{6})\] (.*)$")

TEMPLATES = [
    (1, re.compile(r"^Connection opened from \d+\.\d+\.\d+\.\d+$")),
    (2, re.compile(r"^User \w+ authenticated$")),
    (3, re.compile(r"^Read \d+ bytes from block blk_\d+$")),
    (4, re.compile(r"^Wrote \d+ bytes to block blk_\d+$")),
    (5, re.compile(r"^Cache hit for key k\d{4}$")),
    (6, re.compile(r"^Transaction tx\d+ committed$")),
    (7, re.compile(r"^Connection closed after \d+ ms$")),
    (8, re.compile(r"^Retrying operation attempt \d+$")),
    (9, re.compile(r"^Authentication failed for user \w+$")),
    (10, re.compile(r"^Operation timed out after \d+ ms$")),
    (11, re.compile(r"^Disk I/O error on device sd[a-c]$")),
    (12, re.compile(r"^Checksum mismatch on block blk_\d+$")),
]

def match_template(msg):
    for eid, rx in TEMPLATES:
        if rx is not None and rx.match(msg):
            return eid
    return None

sessions = collections.OrderedDict()
counts = collections.Counter()
unmatched = []
parsed = 0

with open("data/app.log") as fh:
    for line in fh:
        m = LINE.match(line.rstrip("\n"))

        if not m:
            unmatched.append(line.strip())
            continue

        _, _, sid, msg = m.groups()
        eid = match_template(msg)

        if eid is None:
            unmatched.append(line.strip())
            continue

        sessions.setdefault(sid, []).append(eid)
        counts[eid] += 1
        parsed += 1

print(f"parsed lines   : {parsed}")
print(f"unmatched lines: {len(unmatched)}")

for u in unmatched[:3]:
    print(f"   e.g. {u}")

print(f"sessions       : {len(sessions)}")
print("template counts:", " ".join(
    f"E{k}={counts[k]}" for k in sorted(counts)
))

labels = pd.read_csv("data/session_labels.csv")

df = pd.DataFrame({
    "session_id": list(sessions.keys()),
    "events": [" ".join(map(str, v)) for v in sessions.values()],
})

df = df.merge(
    labels, on="session_id", how="left"
).sort_values("session_id")

df.to_csv("data/events.csv", index=False)

print(f"wrote data/events.csv ({len(df)} sessions, {int(df.label.sum())} anomalous)")
