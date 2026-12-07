import csv
import json
from pathlib import Path
from lab.common import ROOT


def fresh_output(requested=None, prefix="diagnosis"):
    if requested:
        path = Path(requested).resolve()
        path.mkdir(parents=True, exist_ok=False)
        return path
    root = ROOT / "diagnostic_runs"
    index = 1
    while (root / f"{prefix}_{index:03d}").exists():
        index += 1
    path = root / f"{prefix}_{index:03d}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def completed_rows(run, step, filename="episodes.csv"):
    """Resume logs may overlap. Newest session owns each completed end-step."""
    by_step, raw, duplicates, conflicts = {}, 0, 0, 0
    for path in sorted((Path(run) / "logs").glob(f"session_*/{filename}")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                position = int(row["global_step"])
                if position > step:
                    continue
                raw += 1
                if position in by_step:
                    duplicates += 1
                    conflicts += int(row != by_step[position])
                by_step[position] = row
    return [by_step[k] for k in sorted(by_step)], {"raw_rows": raw, "duplicate_steps": duplicates,
                                                  "conflicting_duplicates": conflicts}
