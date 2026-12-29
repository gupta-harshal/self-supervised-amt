"""Print matched held-out scores from two synthetic experiment summaries."""
import argparse
import json
from pathlib import Path


def compare(paths):
    print("| Features | Labels | Baseline F1 | SSL F1 | Change | SSL offset F1 | SSL frame F1 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for path in paths:
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["data_source"] != "synthetic":
            raise ValueError("This comparison is for synthetic runs only")
        arms = {r["arm"]: r["test"] for r in summary["runs"].values() if "arm" in r}
        for arm, base in arms.items():
            if not arm.startswith("baseline-"):
                continue
            fraction = arm.split("-")[1]
            ssl = arms["ssl-" + fraction]
            delta = ssl["note_f1"] - base["note_f1"]
            print(f"| {path.stem.removesuffix('-summary')} | {fraction} | "
                  f"{base['note_f1']:.3f} | {ssl['note_f1']:.3f} | {delta:+.3f} | "
                  f"{ssl['note_with_offset_f1']:.3f} | {ssl['frame_f1']:.3f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    compare(parser.parse_args().summaries)
