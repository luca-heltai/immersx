#!/usr/bin/env python3
"""Prepare a Z-Anatomy case from the tutorial CSV without running a solver."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CASES = {
    "normal_pressure": "normal_pressure",
    "severe_hypertension": "severe_hypertension",
    "intact": "compact_craniotomy",
    "open_superior": "compact_craniotomy",

}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new working directory")
    args = parser.parse_args()

    template = (ROOT / "cases" / args.case / "parameters.prm.in").read_text()
    assets = args.assets.resolve()
    network = assets / "network"
    mesh = next(line.split("=", 1)[1].strip()
                for line in template.splitlines() if "set Grid generator =" in line)
    mesh = Path(mesh.replace("@ASSETS@", str(assets)))
    if not mesh.is_file() or not (network / "manifest").is_file():
        parser.error("extract the release archive and point --assets to its top-level directory")

    profile = CASES[args.case]
    source = json.loads((ROOT / "provenance.json").read_text())[profile]
    with (ROOT / "driving.csv").open(newline="") as stream:
        samples = [row for row in csv.DictReader(stream) if row["case"] == profile]
    time = [float(row["time_s"]) for row in samples]
    if (len(time) != source["samples"] or not time or
            [time[0], time[-1]] != source["window_s"] or
            not all(math.isfinite(t) for t in time) or
            any(right <= left for left, right in zip(time, time[1:]))):
        parser.error(f"unexpected time grid for {profile} in driving.csv")

    histories = {}
    for filename, column, native_name in (
        ("inflow.csv", "inflow_m3_s", "flow_m3_s"),
        ("venous.csv", "venous_pressure_Pa", "pressure_Pa"),
    ):
        if not all(math.isfinite(float(row[column])) for row in samples):
            parser.error(f"non-finite sample in {column}")
        data = f"time_s,{native_name}\n" + "".join(
            f"{row['time_s']},{row[column]}\n" for row in samples
        )
        digest = hashlib.sha256(data.encode("ascii")).hexdigest()
        if digest != source["native_input_sha256"][filename]:
            parser.error(f"{filename} does not match the archived history")
        histories[filename] = data

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for filename, data in histories.items():
        (output / filename).write_text(data, encoding="ascii", newline="\n")
    deck = (template.replace("@ASSETS@", str(assets))
            .replace("@NETWORK@", str(network))
            .replace("@INFLOW@", str(output / "inflow.csv"))
            .replace("@VENOUS@", str(output / "venous.csv")))
    (output / "parameters.prm").write_text(deck)
    (output / "parse.prm").write_text(deck.replace("set Parse only = false", "set Parse only = true"))
    print(output / "parameters.prm")


if __name__ == "__main__":
    main()
