"""Asks a paper how its model was tested, and answers only from passages found in that paper.

Finding passages: the text is cut into passages of up to 120 words, at sentence ends. A small open
embedding model that runs on this computer (bge-small-en-v1.5, MIT licence) turns the passages and the
question into vectors, and the closest passages are returned. Plain keyword search (BM25) is the one to beat.
Result of the first run (results/literature_find.txt): vectors alone did not beat keywords, both together did.
So the agent searches with both.

Answering: a Gemini agent on Google ADK searches the paper with a tool and files a report with a quote.
A gate blocks any report whose quote is not in the paper word for word.

Rules, fixed on 24 Dec 2026 before the first run:
  1. Test set: the 30 papers of table.csv. gold.json has a phrase from the sentence that says how the test
     data were kept apart. The phrases were picked while reading, before this program existed.
  2. Finding is scored by how often a passage with that phrase is among the first 1, 3 and 5. One question,
     written once and not tuned: QUERY below.
  3. Answering is scored against the "same individuals" column of table.csv.
  4. Only if the answers agree with at least 27 of the 30 is the agent used to count more papers.
  5. Added at 23:35 that day: the day's free requests for Gemini 3.5 Flash-Lite ran out after 7 papers (6 agreed). All 30 are
     also answered by Gemini 3.1 Flash-Lite. Both scores are reported, whichever is better.

    python literature/ask.py find          # no key needed
    python literature/ask.py answer        # needs GOOGLE_API_KEY
"""
import argparse
import asyncio
import csv
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import search as pmc  # noqa: E402

QUERY = "How were the data split into training and test sets, and which cross-validation was used?"
RULES = """You read one scientific paper and say how its prediction model was tested. Find the right passages with
search_paper. Try more than one search if the first does not settle it. Then file your answer with report.

tested_on_training_individuals: "yes" if at least one reported result was tested on people or animals whose other
data were in the training set (for example random folds over trials or samples, or later data of the same people),
"no" if every result was tested only on people or animals the model had never seen.
quote: the sentence from the paper that shows this, copied word for word."""


def text(pmcid):
    """The body of an open-access paper. Kept in cache/, which is not shared."""
    f = HERE.parent / "cache" / "papers" / f"{pmcid}.xml"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pmc.get(pmc.FULL + pmcid[3:]))
        time.sleep(0.35)
    body = ET.fromstring(f.read_bytes()).find(".//body")
    return " ".join(" ".join("".join(p.itertext()).split()) for p in body.iter("p"))


def passages(t, most=120):
    out, words = [], 0
    for s in re.split(r"(?<=[.;?!])\s+(?=[A-Z(])", t):
        n = len(s.split())
        if not out or words + n > most:
            out.append(s)
            words = n
        else:
            out[-1] += " " + s
            words += n
    return out


class Vectors:
    """Cosine similarity between embeddings."""
    model = None

    def __init__(self, P):
        if Vectors.model is None:
            from fastembed import TextEmbedding
            Vectors.model = TextEmbedding("BAAI/bge-small-en-v1.5")
        self.V = np.array(list(self.model.embed(P)))

    def score(self, q):
        return self.V @ np.array(next(iter(self.model.query_embed(q))))


class Keywords:
    """BM25 with the usual settings."""
    def __init__(self, P):
        self.D = [Counter(re.findall(r"[a-z0-9]+", p.lower())) for p in P]
        self.n = np.array([sum(d.values()) for d in self.D])
        self.df = Counter(w for d in self.D for w in d)

    def score(self, q):
        s = np.zeros(len(self.D))
        for w in set(re.findall(r"[a-z0-9]+", q.lower())):
            idf = math.log(1 + (len(self.D) - self.df[w] + 0.5) / (self.df[w] + 0.5))
            tf = np.array([d[w] for d in self.D])
            s += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * self.n / self.n.mean()))
        return s


def place(score):
    return np.argsort(np.argsort(-score))


class Both:
    """Merges the two rankings in the usual way (reciprocal rank fusion)."""
    def __init__(self, P):
        self.parts = Vectors(P), Keywords(P)

    def score(self, q):
        return sum(1 / (60 + place(s.score(q))) for s in self.parts)


def find():
    gold, rank, sizes = json.loads((HERE / "gold.json").read_text()), {"vectors": [], "keywords": [], "both": []}, []
    for k, phrase in gold.items():
        P = passages(text(k))
        right = [i for i, p in enumerate(P) if phrase in p]
        assert right, k
        sizes.append(len(P))
        both = Both(P)
        for name, s in zip(rank, (*both.parts, both)):
            rank[name].append(int(min(place(s.score(QUERY))[right])) + 1)
    L = [f"{len(gold)} papers, {sum(sizes)} passages (median {np.median(sizes):.0f} per paper). How often the right passage is found"]
    for name, r in rank.items():
        L.append(f"  {name:9s}" + "   ".join(f"in the first {k}: {sum(x <= k for x in r):2d} of {len(r)}" for k in (1, 3, 5)))
    (HERE.parent / "results" / "literature_find.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


class Paper:
    """The tools and the gate for one paper."""
    def __init__(self, pmcid, most=5):
        self.P, self.answer, self.blocked = passages(text(pmcid)), None, 0
        self.flat, self.index, self.most = self.plain(" ".join(self.P)), Both(self.P), most

    @staticmethod
    def plain(s):
        return re.sub(r"[^a-z0-9%]+", " ", s.lower()).strip()          # quotes may differ in dashes and spaces, not in words

    def tools(self):
        def search_paper(query: str) -> list[str]:
            """Returns the passages of the paper that fit the query best, by meaning and by words."""
            return [self.P[i] for i in np.argsort(-self.index.score(query))[:self.most]]

        def report(tested_on_training_individuals: str, quote: str) -> str:
            """Files the final answer: "yes" or "no", and a sentence copied from the paper."""
            self.answer = (tested_on_training_individuals.strip().lower(), quote)
            return "filed"
        return [search_paper, report]

    def gate(self, tool, args, tool_context):
        q = self.plain(args.get("quote", ""))
        if tool.name == "report" and (len(q.split()) < 6 or q not in self.flat):
            self.blocked += 1
            return {"error": "That quote is not in the paper word for word. Search again and copy a full sentence."}


async def ask(pmcid, model=None):
    from google.adk.agents import LlmAgent

    import harness
    paper, tokens, began = Paper(pmcid), [0, 0], time.time()
    agent = LlmAgent(name="reader", model=model or harness.gemini(45), instruction=RULES, tools=paper.tools(), before_tool_callback=paper.gate)
    await harness.talk(agent, "How was the model in this paper tested?", lambda e: paper.answer, tokens, limit=12, patience=240)
    said, quote = paper.answer or ("gave no answer", "")
    return {"pmcid": pmcid, "same individuals": said, "quote": quote, "blocked": paper.blocked, "tokens_in": tokens[0], "tokens_out": tokens[1],
            "seconds": round(time.time() - began, 1)}


async def answer():
    import harness
    right = {r["pmcid"]: "yes" if r["same individuals"] == "1" else "no" for r in csv.DictReader(open(HERE / "table.csv"))}
    path = HERE.parent / "cache" / f"answers_{harness.MODEL}.jsonl"             # holds quotes, so it is not shared
    rows = {r["pmcid"]: r for r in map(json.loads, open(path))} if path.exists() else {}
    for k in right:
        if k in rows:
            continue
        try:
            rows[k] = await ask(k)
        except Exception as e:
            harness.stop(e, k)
        with open(path, "a") as f:
            f.write(json.dumps(rows[k]) + "\n")
        print(k, "right:", right[k], "agent:", rows[k]["same individuals"], flush=True)
    ok = [k for k in right if rows[k]["same individuals"] == right[k]]
    line = (f"{harness.MODEL}: agrees with {len(ok)} of {len(right)} readings in table.csv; {sum(r['blocked'] for r in rows.values())} reports blocked for a wrong quote; "
            f"median {np.median([r['seconds'] for r in rows.values()]):.0f} s a paper. Differs on: {', '.join(k for k in right if k not in ok) or 'none'}")
    (HERE.parent / "results" / f"literature_answer_{harness.MODEL}.txt").write_text(line + "\n")
    print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("find", "answer"))
    find() if ap.parse_args().what == "find" else asyncio.run(answer())
