"""Rule 2 of search.py, applied to candidates.json from the abstracts alone, before any methods were read.

Position in the list -> kept, or the reason it was passed over. Lists stop at the sixth paper kept.
"""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEPT = {"EEG and alertness": (1, 2, 3, 4, 5, 7), "wearable and glucose": (4, 7, 10, 13, 21, 22),
        "pulse and blood pressure": (0, 1, 3, 4, 5, 6), "wearable and stress or mood": (0, 2, 3, 5, 7, 11),
        "neurons and behaviour": (0, 1, 2, 3, 5, 6)}
PASSED = {"EEG and alertness": {0: "no prediction", 6: "one label per person"},
          "wearable and glucose": {0: "no body signal", 1: "not a living body", 2: "one label per person", 3: "not a living body", 5: "one label per person",
                                   6: "no body signal", 8: "no body signal", 9: "no body signal", 11: "no body signal", 12: "no prediction",
                                   14: "one label per person", 15: "one label per person", 16: "one label per person", 17: "one label per person",
                                   18: "one label per person", 19: "one label per person", 20: "one label per person"},
          "pulse and blood pressure": {2: "one label per person"},
          "wearable and stress or mood": {1: "compares two devices", 4: "protocol", 6: "protocol", 8: "no prediction", 9: "cleans a signal", 10: "one label per person"},
          "neurons and behaviour": {4: "the target is elapsed time"}}


def chosen():
    d = json.loads((HERE / "candidates.json").read_text())
    for topic, keep in KEPT.items():
        assert sorted([*keep, *PASSED[topic]]) == list(range(max(keep) + 1)), topic
        for i in keep:
            x = d[topic][i]
            yield {"topic": topic, "pmcid": x["pmcid"], "doi": x["doi"], "year": x["year"], "journal": x["journal"], "title": html.unescape(x["title"])}


if __name__ == "__main__":
    L = list(chosen())
    (HERE / "chosen.json").write_text(json.dumps(L, indent=1, ensure_ascii=False))
    print(len(L), "papers,", len({x["pmcid"] for x in L}), "different")
