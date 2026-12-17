"""Recompute descriptive counts from the published summaries, without inference."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
THRESHOLD = 0.8421057488361606


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, label):
    if not condition:
        raise ValueError(label)


episodes = rows("autonomous.csv")
scores = rows("boundaries.csv")
trials = rows("corrections.csv")
check(len({e["run_id"] for e in episodes}) == len(episodes) == 15, "episode IDs")
check(len(scores) == 57, "decision count")
successes = actions = early = 0
flagged = {"pilot": [0, 0], "historical": [0, 0]}
for episode in episodes:
    run = episode["run_id"]
    success = episode["success"] == "True"
    steps = int(episode["steps"])
    successes += success
    actions += steps
    decisions = [s for s in scores if s["run"] == run]
    check([int(s["step"]) for s in decisions] == list(range(0, steps, 50)), run)
    for model, counts in flagged.items():
        warnings = []
        for s in decisions:
            check(int(s["success"]) == success and s["seed"] == episode["seed"], run)
            above = float(s[model + "_U"]) > THRESHOLD
            check(above == int(s[model + "_warning"]), run)
            if above:
                warnings.append(int(s["step"]))
        counts[int(success)] += bool(warnings)
        if model == "historical" and not success and warnings:
            early += warnings[0] < int(episode["first_plate_contact"])

check((successes, actions, early) == (11, 2351, 2), "autonomous totals")
check(flagged == {"pilot": [4, 11], "historical": [4, 0]}, "warning counts")
print(f"Autonomous {successes}/{len(episodes)}, {actions} actions")
print("Flagged [failure, success]", flagged, "early historical warnings", early)
check([t["trial"] for t in trials] == list("1234"), "trial IDs")
for t in trials:
    before, human, after = (int(t[k]) for k in ("auto_before", "human", "auto_after"))
    check(before == int(t["request"]) == 100 and float(t["U"]) > THRESHOLD, t)
    check(before + human + after == int(t["steps"]) <= 280, t)
    check((int(t["handback"]) == before + human) if t["handback"] else after == 0, t)
    won = t["trial"] == "3"
    check(t["success"] == t["terminated"] == str(won), t)
    check(t["truncated"] == str(not won) and float(t["reward"]) == won, t)
    check((before, human, after) == (100, 114, 63) if won else t["steps"] == "280", t)
    print("Trial", t["trial"], t["steps"], t["outcome"])
