"""
retrieve.py - Phase 7 (Task 4): pre-task warning.

Input:  one sentence describing planned work, e.g.
        "Shuttering for a bridge pier at 8 m height with a crane working nearby"
Output: the 3 most similar past accidents, quoted with their record IDs, and the controls
        those reports say were missing.

How it finds them (everything runs on CPU, models are open-weight):
  1. BM25 on the narrative words       (good at exact words: "trench", "crane", "asphalt")
  2. bge-base-en-v1.5 embeddings        (good at meaning: "shuttering" ~ "formwork")
  3. Both lists merged with reciprocal rank fusion (no weights to tune)
  4. The top 20 re-scored by a cross-encoder (bge-reranker-base), which reads the query and
     each narrative together. The best 3 are shown.

Every sentence in the warning is either a quote from a retrieved record or one of its labels.
Nothing is generated, so nothing can be made up. A missing control is shown only if the
extraction step found a quote in the report saying it was missing (see extract.py).

Run:
  python retrieve.py "Shuttering for a bridge pier at 8 m height with a crane working nearby"
  python retrieve.py --evaluate     # 20 test queries: writes the judging sheet, then scores it
"""

import argparse
import os
import random
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

os.environ.setdefault("USE_TF", "0")   # PyTorch only; stops transformers from loading TensorFlow

REPORTS_FILE = "data/reports.parquet"
LLM_FILE = "data/llm_predictions.csv"
EMBEDDINGS_FILE = "data/embeddings.npy"
QUERIES_FILE = "data/test_queries.csv"
JUDGE_FILE = "results/retrieval_judgements.csv"
SCORES_FILE = "results/retrieval_scores.csv"

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # what bge expects

def models_on_disk():
    """True if both models were downloaded before (Hugging Face cache)."""
    home = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
    hub = os.environ.get("HF_HUB_CACHE", os.path.join(home, "hub"))
    return all(os.path.isdir(os.path.join(hub, "models--" + m.replace("/", "--")))
               for m in (EMBED_MODEL, RERANK_MODEL))


# If the models are already on disk, never go online (a server may have no internet, and an
# expired Hugging Face login breaks loading). The first run downloads them once.
if models_on_disk():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

DUPLICATES = [            # the same accident written twice; the first copy is kept
    "R01709",   # = R01708
    "R00157",   # = R00136 (same ladder fall, dates differ by two days)
    "R01658",   # = R01657
    "R02180",   # = R02179
    "R02395",   # = R02393 (test record)
    "R02505",   # = R02504
    "R03253",   # = R03252
    "R03853",   # = R03854 (test record, so the test copy is kept)
    "R04229",   # = R04228
]
CANDIDATES = 50             # taken from each of BM25 and embeddings
RERANK_TOP = 20             # how many the cross-encoder re-reads
TOP_K = 3
MORE_CONTROLS = 7          # next closest reports, scanned only for stated missing controls
RRF_K = 60                  # standard constant for reciprocal rank fusion
QUOTE_WORDS = 90            # longest quote shown per record (most narratives are shorter)
METHODS = ["bm25", "embeddings", "hybrid", "hybrid_rerank"]
SEED = 42

STOPWORDS = set("""a an the and or of to in on at for with by from was were is are be been being
his her their its it he she they them this that these those as into onto while when then
employee employees worker workers coworker approximately feet foot p.m a.m""".split())

# Site words used on Indian sites (and in British English) that US reports write differently.
# Added to the query, never replacing it.
SITE_WORDS = {
    "shuttering": "formwork forms",
    "staging": "scaffold",
    "lorry": "truck",
    "tipper": "dump truck",
    "jcb": "backhoe excavator",
    "hydra": "mobile crane",
    "earthing": "grounding",
    "bitumen": "asphalt",
    "tarmac": "asphalt",
    "flyover": "bridge overpass",
}

# How each cause is written in the warning. The hazard list is built only from the labels
# of the closest reports, so it says what happened in them, not what might happen.
HAZARD_NAMES = {
    "fall_from_height": "Falls from height",
    "struck_by": "Struck by a moving or falling object, vehicle or machine",
    "caught_in_between": "Caught in or between (collapses, cave-ins, crushed by machines)",
    "electrocution": "Electric shock",
    "other": "Other harm (e.g. explosions, fumes or bad air, crashes)",
}
NOT_EQUIPMENT = {"none", "not_stated", "other"}
DEATH_WORDS = re.compile(r"\b(killed|died|dies|death|fatal|fatally)\b", re.I)
WEAK_MATCH = 0.05           # below this re-ranker score the warning says the match is weak (set from my judgements)

CONTROL_NAMES = {
    "fall_protection": "Fall protection (harness tied off, guardrails, covered openings)",
    "cave_in_protection": "Cave-in protection (shoring, sloping, trench box)",
    "electrical_safety": "Electrical safety (de-energize / lock out, distance from power lines)",
    "machine_guarding_lockout": "Machine guarding / lockout",
    "traffic_control": "Traffic control (barriers, spotter, backup alarm)",
    "load_securing": "Load securing and rigging (nobody under a suspended load)",
    "equipment_setup": "Equipment set up and used correctly",
    "ppe": "Personal protective equipment",
}


# ---------------- Loading ----------------
def load_records():
    reports = pd.read_parquet(REPORTS_FILE)[["record_id", "narrative"]]
    labels = pd.read_csv(LLM_FILE, keep_default_na=False)
    keep = ["record_id", "cause", "activity", "equipment", "missing_control", "control_evidence"]
    records = reports.merge(labels[keep], on="record_id", how="left")
    records = records[~records["record_id"].isin(DUPLICATES)].reset_index(drop=True)
    return records


def expand_query(query):
    extra = [SITE_WORDS[w] for w in re.findall(r"[a-z]+", query.lower()) if w in SITE_WORDS]
    return query + (" (" + ", ".join(extra) + ")" if extra else "")


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


# ---------------- The search engine ----------------
class Retriever:
    def __init__(self, records, use_reranker=True):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.records = records
        self.ids = records["record_id"].tolist()
        self.bm25 = BM25Okapi([tokenize(t) for t in records["narrative"]])
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.doc_vectors = self.load_or_build_embeddings()
        self.reranker = CrossEncoder(RERANK_MODEL) if use_reranker else None

    def load_or_build_embeddings(self):
        """Embeddings are cached, and rebuilt if the record list changed."""
        if os.path.exists(EMBEDDINGS_FILE):
            saved = np.load(EMBEDDINGS_FILE, allow_pickle=True).item()
            if saved["ids"] == self.ids:
                return saved["vectors"]
        print(f"Embedding {len(self.ids)} narratives (one time, about a minute on CPU)...")
        vectors = self.embedder.encode(self.records["narrative"].tolist(), batch_size=32,
                                       normalize_embeddings=True, show_progress_bar=True)
        np.save(EMBEDDINGS_FILE, {"ids": self.ids, "vectors": vectors})
        return vectors

    def bm25_ranking(self, query):
        scores = self.bm25.get_scores(tokenize(query))
        return list(np.argsort(-scores)[:CANDIDATES])

    def embedding_ranking(self, query):
        q = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        scores = self.doc_vectors @ q
        return list(np.argsort(-scores)[:CANDIDATES])

    @staticmethod
    def fuse(*rankings):
        """Reciprocal rank fusion: a record high in either list ends up high."""
        score = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                score[idx] = score.get(idx, 0) + 1 / (RRF_K + rank + 1)
        return sorted(score, key=score.get, reverse=True)

    def rerank(self, query, ranking):
        """Re-scores the top of the ranking. Returns (row, score) pairs, best first.
        The score is the re-ranker's match score between 0 and 1."""
        top = ranking[:RERANK_TOP]
        pairs = [(query, self.records.loc[i, "narrative"]) for i in top]
        # One pair at a time: in a batch every report is padded to the longest one, which made
        # a search about twice as slow on CPU (10 s vs 5 s). The scores are the same.
        scores = self.reranker.predict(pairs, batch_size=1)
        order = np.argsort(-np.array(scores))
        return [(top[i], float(scores[i])) for i in order]

    def search_scored(self, query, k=TOP_K):
        """The final method (hybrid + re-ranker), with the match score of each record."""
        query = expand_query(query)
        fused = self.fuse(self.bm25_ranking(query), self.embedding_ranking(query))
        return self.rerank(query, fused)[:k]

    def search(self, query, method="hybrid_rerank", k=TOP_K):
        """Returns row positions of the top k records."""
        query = expand_query(query)
        if method == "bm25":
            ranking = self.bm25_ranking(query)
        elif method == "embeddings":
            ranking = self.embedding_ranking(query)
        else:
            ranking = self.fuse(self.bm25_ranking(query), self.embedding_ranking(query))
            if method == "hybrid_rerank":
                ranking = [i for i, _ in self.rerank(query, ranking)]
        return ranking[:k]


# ---------------- The warning (built only from the retrieved records) ----------------
def sentences(text):
    return [x for x in re.split(r"(?<=[.!?])\s+", text) if x]


def short_quote(narrative, max_words=QUOTE_WORDS):
    """The narrative without its date opening. If it is long, the opening sentences and the
    closing sentences (where the outcome usually is), joined by '...'."""
    text = re.sub(r"^(At|On)\s.{0,60}?\d{4},\s*", "", narrative.strip())
    text = text[0].upper() + text[1:]
    if len(text.split()) <= max_words:
        return text
    parts = sentences(text)
    head, tail = [], []
    budget = max_words
    while parts and len(parts[-1].split()) <= budget // 2 and len(tail) < 2:
        tail.insert(0, parts.pop())
        budget -= len(tail[0].split())
    while parts and len(parts[0].split()) <= budget:
        head.append(parts.pop(0))
        budget -= len(head[-1].split())
    return " ".join(head) + (" ... " if parts else " ") + " ".join(tail)


def stated_control(r):
    """(control, quote) if the report says a control was missing, else None."""
    if r["missing_control"] != "unclear" and r["control_evidence"]:
        return r["missing_control"], r["control_evidence"]
    return None


def shared_words(query, narrative):
    """Query words (with site words added) that also appear in the report. Words of 5+ letters
    match on their first 5 letters, so 'trench' matches 'trenches'."""
    report = set(tokenize(narrative))
    stems = {w[:5] for w in report if len(w) >= 5}
    found = []
    for w in dict.fromkeys(tokenize(expand_query(query))):
        if w in report or (len(w) >= 5 and w[:5] in stems):
            found.append(w)
    return found[:8]


def hazards_seen(records, top_rows, next_rows):
    """Which causes the closest reports show, with counts, record IDs and the equipment involved."""
    hazards = []
    for cause, name in HAZARD_NAMES.items():
        top = [records.loc[i] for i in top_rows if records.loc[i, "cause"] == cause]
        nxt = [records.loc[i] for i in next_rows if records.loc[i, "cause"] == cause]
        if not top and not nxt:
            continue
        both = top + nxt
        equipment = sorted({r["equipment"] for r in both} - NOT_EQUIPMENT)
        hazards.append({
            "cause": cause,
            "hazard": name,
            "in_top_reports": [r["record_id"] for r in top],
            "in_next_reports": [r["record_id"] for r in nxt],
            "equipment": equipment,
            "deaths_described": sum(bool(DEATH_WORDS.search(r["narrative"])) for r in both),
        })
    hazards.sort(key=lambda h: (len(h["in_top_reports"]), len(h["in_next_reports"])), reverse=True)
    return hazards


def find_similar(query, retriever):
    """The warning as data, built only from the closest records:
      - accidents: the 3 closest, quoted, with match score and the words they share with the query
      - hazards: what happened in the 3 closest and the next 7 (from their labels)
      - controls: missing controls the 3 closest state, with the quote
      - controls_in_next_reports: the same for the next 7 (less similar)"""
    records = retriever.records
    scored = retriever.search_scored(query, k=TOP_K + MORE_CONTROLS)
    top_rows = [i for i, _ in scored[:TOP_K]]
    next_rows = [i for i, _ in scored[TOP_K:]]

    accidents, controls, more = [], {}, {}
    for i, score in scored[:TOP_K]:
        r = records.loc[i]
        found = stated_control(r)
        words = shared_words(query, r["narrative"])
        accidents.append({
            "record_id": r["record_id"],
            "match_score": round(score, 2),
            "why_it_matches": ("Shares the words: " + ", ".join(words)) if words
                              else "Matched by meaning (no words in common)",
            "quote": short_quote(r["narrative"]),
            "cause": r["cause"],
            "activity": r["activity"],
            "equipment": r["equipment"],
            "missing_control": found[0] if found else "unclear",
            "control_quote": found[1] if found else "",
        })
        if found:
            controls.setdefault(found[0], []).append(r["record_id"])
    for i in next_rows:
        found = stated_control(records.loc[i])
        if found:
            more.setdefault(found[0], []).append(
                {"record_id": records.loc[i, "record_id"], "control_quote": found[1]})

    best = scored[0][1] if scored else 0.0
    return {
        "query": query,
        "weak_match": best < WEAK_MATCH,
        "hazards": hazards_seen(records, top_rows, next_rows),
        "controls": [{"control": c, "name": CONTROL_NAMES.get(c, c), "record_ids": ids}
                     for c, ids in controls.items()],
        "controls_in_next_reports": [{"control": c, "name": CONTROL_NAMES.get(c, c), "records": refs}
                                     for c, refs in more.items()],
        "accidents": accidents,
    }


def format_warning(w):
    """The same warning as plain text, for the command line."""
    lines = [f"Planned work: {w['query']}", ""]
    if w["weak_match"]:
        lines += ["Weak match: no past report is close to this work. Read the reports below with care.", ""]

    lines.append(f"HAZARDS SEEN in the {TOP_K} closest reports (and the next {MORE_CONTROLS}):")
    for h in w["hazards"]:
        where = f"{len(h['in_top_reports'])} of the {TOP_K} closest"
        if h["in_top_reports"]:
            where += f" ({', '.join(h['in_top_reports'])})"
        where += f", {len(h['in_next_reports'])} of the next {MORE_CONTROLS}"
        extra = f"; equipment: {', '.join(h['equipment'])}" if h["equipment"] else ""
        lines.append(f"  - {h['hazard']}: {where}{extra}; deaths described: {h['deaths_described']}")

    lines.append("")
    lines.append("CONTROLS DOCUMENTED AS MISSING:")
    if w["controls"]:
        for c in w["controls"]:
            lines.append(f"  - {c['name']}: {', '.join(c['record_ids'])}")
    else:
        lines.append(f"  None of the {TOP_K} closest reports states which control was missing.")
    for c in w["controls_in_next_reports"]:
        refs = "; ".join(f"{x['record_id']} (\"{x['control_quote']}\")" for x in c["records"])
        lines.append(f"  - In the next {MORE_CONTROLS} (less similar): {c['name']}: {refs}")

    lines += ["", f"THE {TOP_K} CLOSEST PAST ACCIDENTS:"]
    for n, a in enumerate(w["accidents"], start=1):
        lines.append("")
        lines.append(f"{n}. [{a['record_id']}] match {a['match_score']:.2f}. {a['why_it_matches']}.")
        lines.append(f"   \"{a['quote']}\"")
        lines.append(f"   Cause: {a['cause']}. Activity: {a['activity']}. Equipment: {a['equipment']}.")
        if a["control_quote"]:
            lines.append(f"   Missing control: {a['missing_control']}. The report says: \"{a['control_quote']}\"")
        else:
            lines.append("   Missing control: the report does not say which control was missing.")
    return "\n".join(lines)


def warn(query, retriever):
    w = find_similar(query, retriever)
    return format_warning(w), [a["record_id"] for a in w["accidents"]]


# ---------------- Evaluation on the 20 test queries ----------------
def write_judging_sheet(retriever, queries):
    """One row per (query, record) found by any method, shuffled and without the method name,
    so I judge relevance without knowing which method found it."""
    rows = []
    for _, q in queries.iterrows():
        found = set()
        for method in METHODS:
            found.update(retriever.ids[i] for i in retriever.search(q["query"], method))
        for rid in sorted(found):
            narrative = retriever.records.loc[retriever.ids.index(rid), "narrative"]
            rows.append({"query_id": q["query_id"], "query": q["query"], "record_id": rid,
                         "narrative": narrative, "relevance": ""})
    random.Random(SEED).shuffle(rows)
    sheet = pd.DataFrame(rows).sort_values("query_id", kind="stable")
    sheet.to_csv(JUDGE_FILE, index=False)
    print(f"Wrote {len(sheet)} rows to {JUDGE_FILE}. Fill 'relevance' with 2 / 1 / 0, "
          f"then run python retrieve.py --evaluate again.")


def dcg(gains):
    return sum(g / np.log2(rank + 2) for rank, g in enumerate(gains))


def score_methods(retriever, queries, judged):
    grade = {(r.query_id, r.record_id): int(r.relevance) for r in judged.itertuples()}
    rows = []
    for method in METHODS:
        precision, ndcg = [], []
        for _, q in queries.iterrows():
            ids = [retriever.ids[i] for i in retriever.search(q["query"], method)]
            gains = [grade[(q["query_id"], rid)] for rid in ids]
            # the best possible top 3 for this query, from every record judged for it
            all_gains = sorted((g for (qid, _), g in grade.items() if qid == q["query_id"]), reverse=True)
            ideal = dcg(all_gains[:TOP_K])
            precision.append(sum(g >= 1 for g in gains) / TOP_K)
            ndcg.append(dcg(gains) / ideal if ideal else 0.0)
        rows.append({"method": method, "precision_at_3": round(np.mean(precision), 2),
                     "ndcg_at_3": round(np.mean(ndcg), 2),
                     "queries_with_no_relevant_hit": sum(p == 0 for p in precision)})
    scores = pd.DataFrame(rows)
    scores.to_csv(SCORES_FILE, index=False)
    print(scores.to_string(index=False))


def evaluate(retriever):
    queries = pd.read_csv(QUERIES_FILE)
    if not os.path.exists(JUDGE_FILE):
        write_judging_sheet(retriever, queries)
        return
    judged = pd.read_csv(JUDGE_FILE, keep_default_na=False)
    blank = (judged["relevance"].astype(str).str.strip() == "").sum()
    if blank:
        print(f"{blank} rows in {JUDGE_FILE} still have no relevance. Fill them in first.")
        return
    score_methods(retriever, queries, judged)


def main():
    parser = argparse.ArgumentParser(description="Pre-task warning from past accident reports")
    parser.add_argument("query", nargs="?", help="one sentence describing the planned work")
    parser.add_argument("--evaluate", action="store_true", help="run the 20 test queries")
    args = parser.parse_args()

    retriever = Retriever(load_records())
    if args.evaluate:
        evaluate(retriever)
    elif args.query:
        text, _ = warn(args.query, retriever)
        print(text)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
