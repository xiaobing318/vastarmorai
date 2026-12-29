"""Synthetic measurements and worker identity for capacity probes."""
import json


KEY = "a" * 64

BINDING = "e" * 64
FOREGROUND = {"key": KEY, "binding": BINDING, "foreground": [12, 15]}


def wave(width, **changes):
    row = dict(key=KEY, binding=BINDING, width=width, vram=[8, 9], ram=10, cpu=1.5, peak=width, elapsedMs=20,
               tailMs=1.2, success=True, tokens=4096, purposes=["understand"])
    return {**row, **changes}


def sample(width, prefill=False):
    count = 1 if prefill else 20
    groups = [["understand"] * width for _ in range(count)]
    start = 100 * width + (50 if prefill else 0)
    total = 5000 if prefill else 200
    row = dict(runId="sample-run", workerPid=123, model="SmartXH", width=width, prefill=prefill,
               waves=list(range(start, start + count)), lastSlots=[0] * count, purposesByWave=groups,
               calibrationByWave=[[BINDING] * width for _ in range(count)],
               purposes=sorted(set(sum(groups, []))), resumed=count - 1, unreleased=0, cancel=[30] * count,
               slotRelease=[total - 25] * count, entryToRelease=[total] * count, maxEntryToReleaseMs=total,
               baseline=[], preempting=[400] * count)
    if not prefill:
        row.update(baseline=[100] * 20, preempting=[800, *([400] * 19)], baselineP95=100,
                   preemptingP95=400, incrementP95=300)
    return row


def probe(session, *widths):
    for width in widths:
        for prefill in (False, True):
            session.record(width, prefill, sample(width, prefill))


def write(root, *rows):
    path = root / "vision-measurements.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    path.chmod(0o600)
    return path
