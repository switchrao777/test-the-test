"""How do recent papers test a claim like "this body signal predicts that outcome"?

Rules, fixed on 24 Dec 2026 before any paper's methods were read:
  1. Five fixed searches in Europe PMC, open-access research articles from 2024 on, newest first.
  2. Going down each list, the first 6 papers that qualify are kept. A paper qualifies if it predicts
     something that changes over time in a person or animal (a state, a behaviour, a health measure)
     from that individual's own recorded signals, and reports how well it did. Reviews, protocols, and
     papers with one label per person (a diagnosis) do not qualify. This is judged from the abstract.
  3. For each paper, from its methods: how training and test data were separated, and what the result
     was compared with. "Unclear" is an allowed answer.
  4. Question of interest: how many compared the signal with another individual's signal, or with a
     model that only knows the time?

    python search.py            # writes candidates.json and, for each paper, the sentences that matter
"""
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
FULL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&rettype=xml&id="     # same papers, much faster
ML = 'TITLE_ABS:("machine learning" OR "deep learning" OR "neural network" OR regression)'
SEARCHES = {
    "EEG and alertness": f'TITLE_ABS:(EEG) AND TITLE_ABS:(drowsiness OR vigilance OR fatigue OR "reaction time") AND TITLE_ABS:(predict* OR estimat* OR detect*) AND {ML}',
    "wearable and glucose": f'TITLE_ABS:(glucose) AND TITLE_ABS:(wearable OR "non-invasive" OR noninvasive OR smartwatch) AND TITLE_ABS:(predict* OR estimat*) AND {ML}',
    "pulse and blood pressure": f'TITLE_ABS:("blood pressure") AND TITLE_ABS:(PPG OR photoplethysmography OR cuffless) AND TITLE_ABS:(predict* OR estimat*) AND {ML}',
    "wearable and stress or mood": f'TITLE_ABS:(wearable OR smartwatch OR wristband) AND TITLE_ABS:(stress OR mood OR pain) AND TITLE_ABS:(predict* OR detect*) AND {ML}',
    "neurons and behaviour": 'TITLE_ABS:(decod*) AND TITLE_ABS:(arousal OR pupil OR running OR behavior OR behaviour) AND TITLE_ABS:("calcium imaging" OR neuropixels OR "population activity" OR "neural population")',
}
KEY = re.compile(r"cross.?validat|leave.one|hold.?out|held.?out|train(?:ing)?[ -/]*(?:and|/)? ?test|split|random(?:ly)? (?:divid|select|partition|shuffl|assign)|"
                 r"shuffl|permut|surrogate|chance level|circular|time.?shift|baseline model|persistence|mean predictor|subject.independent|subject.dependent|unseen (?:subject|participant|patient)", re.I)


def get(url):
    for _ in range(4):
        try:
            return urllib.request.urlopen(url, timeout=25).read()
        except Exception:
            time.sleep(2)
    return None


def methods(pmcid):
    """Sentences about splitting and comparing, with the section each came from."""
    raw = get(FULL + pmcid[3:])
    if not raw:
        return None
    out = []
    for sec in ET.fromstring(raw).iter("sec"):
        name = " ".join("".join(sec.find("title").itertext()).split()) if sec.find("title") is not None else ""
        for p in sec.findall("p"):
            for s in re.split(r"(?<=[.;])\s+(?=[A-Z(])", " ".join("".join(p.itertext()).split())):
                if KEY.search(s) and (name[:60], s[:420]) not in out:
                    out.append((name[:60], s[:420]))
    return out


def newest(topic):
    """The newest 25 hits of one search."""
    full = f'({SEARCHES[topic]}) AND OPEN_ACCESS:Y AND IN_EPMC:Y AND SRC:MED AND FIRST_PDATE:[2024-01-01 TO 2026-12-24] AND NOT PUB_TYPE:(review)'
    r = json.loads(get(API + "search?" + urllib.parse.urlencode({"query": full, "format": "json", "resultType": "core", "pageSize": 25,
                                                                 "sort": "P_PDATE_D desc"})))
    return r["hitCount"], [{"pmcid": x.get("pmcid"), "doi": x.get("doi"), "year": x.get("pubYear"), "title": x["title"],
             "journal": x.get("journalInfo", {}).get("journal", {}).get("title"),
             "abstract": re.sub(r"<[^>]+>", " ", x.get("abstractText", ""))} for x in r["resultList"]["result"]]


def main():
    with ThreadPoolExecutor(5) as pool:
        found = dict(zip(SEARCHES, pool.map(newest, SEARCHES)))
    for topic, (hits, kept) in found.items():
        print(topic, hits, "hits, kept the newest", len(kept))
    found = {topic: kept for topic, (_, kept) in found.items()}
    (HERE / "candidates.json").write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
