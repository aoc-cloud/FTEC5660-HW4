from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hw4
from hw4 import (Document, company_key, chunk_document, generate, load_corpus,
                 load_json, parse_query, retrieval_hit)
from rank_bm25 import BM25Okapi
from langchain_text_splitters import RecursiveCharacterTextSplitter

MAX_RETRIEVED = 5



def b0_chunks(html: str, file_name: str) -> list[Document]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    title = soup.find("title").get_text(strip=True) if soup.find("title") else ""
    h1 = soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else ""
    company = hw4._squash(h1).split("(")[0].strip()
    if "Earnings Call" in title:
        doc_type, fiscal_year = "earnings_call", hw4._first_year(title)
    elif "results review" in title:
        doc_type, fiscal_year = "research_report", hw4._first_year(title)
    else:
        subtitle = soup.select_one(".subtitle")
        subtitle_text = subtitle.get_text(" ", strip=True) if subtitle else title
        doc_type, fiscal_year = "annual_report", hw4._first_year(subtitle_text) or hw4._first_year(title)
    text = soup.get_text("\n", strip=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=0)
    meta = {"source": file_name, "company": company,
            "fiscal_year": fiscal_year, "doc_type": doc_type}
    return [Document(page_content=piece, metadata=dict(meta))
            for piece in splitter.split_text(text)]


def bm25_default(texts: list[str]) -> BM25Okapi:
    return BM25Okapi([text.lower().split() for text in texts])



def _candidates(chunks: list[Document], parsed: dict) -> list[Document]:
    year, doc_type = parsed["fiscal_year"], parsed["doc_type"]
    out = []
    for chunk in chunks:
        meta = chunk.metadata
        if meta.get("doc_type") != doc_type:
            continue
        if company_key(meta.get("company", "")) not in {company_key(n) for n in parsed["companies"]}:
            continue
        if doc_type == "annual_report" and year is not None \
                and meta.get("fiscal_year") not in (year, year + 1):
            continue
        out.append(chunk)
    return out


def _per_company_pick(ranked: list, parsed: dict, cap: int) -> list[Document]:
    picks = []
    for name in parsed["companies"]:
        key = company_key(name)
        picks.extend([c for _, c in ranked if company_key(c.metadata.get("company", "")) == key][:2])
    used = {id(c) for c in picks}
    for _, c in ranked:
        if len(picks) >= cap:
            break
        if id(c) not in used:
            picks.append(c)
    return picks[:cap]


def retrieve_v(chunks: list[Document], question: str, variant: str, index_by_variant: dict) -> list[Document]:
    parsed = parse_query(question)
    use_filter = variant >= "V2"

    if use_filter:
        candidates = _candidates(chunks, parsed)
    else:
        candidates = list(chunks)
    if not candidates:
        return []


    if variant >= "V3":
        bm25 = index_by_variant["stem"]
        query = hw4._query_tokens(question, parsed["companies"], parsed["fiscal_year"], parsed["doc_type"])
        scores = {id(c): s for c, s in zip(chunks, bm25.get_scores(query))}
    else:
        bm25 = index_by_variant["b0"] if variant == "B0" else index_by_variant["plain"]
        scores = {id(c): s for c, s in zip(chunks, bm25.get_scores(question.lower().split()))}


    preferred = variant >= "V5"
    ranked = sorted(((scores[id(c)], c) for c in candidates),
                    key=lambda pair: (pair[1].metadata.get("fiscal_year") == parsed["fiscal_year"] if preferred else 0,
                                      pair[0]),
                    reverse=True)

    if variant >= "V4" and len(parsed["companies"]) >= 2:
        result = _per_company_pick(ranked, parsed, MAX_RETRIEVED)
    else:
        result = [c for _, c in ranked[:MAX_RETRIEVED]]


    if variant >= "V6":
        if not parsed["companies"]:
            return []
        for name in parsed["companies"]:
            if company_key(name) not in hw4.KNOWN_COMPANIES:
                return []
        year, doc_type = parsed["fiscal_year"], parsed["doc_type"]
        if doc_type == "annual_report" and year not in (None, 2023, 2024, 2025):
            return []
        if doc_type == "earnings_call" and year not in (None, 2024, 2025, 2026):
            return []
        if doc_type == "research_report" and year not in (None, 2024, 2025, 2026, 2027):
            return []
        if result and not hw4._gate_passes(question, parsed["companies"], year, doc_type, result):
            return []


    if variant >= "V7":
        if result and not hw4._llm_answerable(question, result):
            return []
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-folder", default="public_test")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")



    v1_chunks = {}
    for file_name, html in corpus.items():
        v1_chunks[file_name] = chunk_document(file_name, html)
    chunks_v1 = [c for f in sorted(v1_chunks) for c in v1_chunks[f]]
    chunks_b0 = [c for f in sorted(corpus) for c in b0_chunks(corpus[f], f)]

    index_by_variant = {
        "b0":    bm25_default([c.page_content for c in chunks_b0]),
        "plain": bm25_default([c.page_content for c in chunks_v1]),
        "stem":  BM25Okapi([hw4._tokenize(c.page_content) for c in chunks_v1]),
    }

    variants = ["B0", "V1", "V2", "V3", "V4", "V5", "V6", "V7"]
    final_index = hw4.build_index(chunks_v1)
    rows = []
    for variant in variants:
        chunks = chunks_b0 if variant == "B0" else chunks_v1
        retrieved: dict[str, list[Document]] = {}
        for qid, question in questions.items():
            if variant == "V7":
                retrieved[qid] = hw4.retrieve(final_index, question)
            else:
                retrieved[qid] = retrieve_v(chunks, question, variant, index_by_variant)


        def answer(qid: str) -> str:
            try:
                return generate(questions[qid], retrieved[qid])
            except Exception as e:
                print(f"generator failed on {qid}: {e!r}")
                return ""

        with ThreadPoolExecutor(max_workers=8) as pool:
            answers = dict(zip(questions, pool.map(answer, questions)))

        answerable = [q for q in questions if ground_truth[q]["evidence"]]
        unanswerable = [q for q in questions if not ground_truth[q]["evidence"]]
        recall = sum(retrieval_hit(retrieved[q], ground_truth[q]) for q in answerable) / len(answerable)
        kept = sum(bool(retrieved[q]) for q in answerable) / len(answerable)
        rejected = sum(not retrieved[q] for q in unanswerable) / len(unanswerable)
        correct = sum(hw4.answer_correct(answers[q], ground_truth[q]) for q in questions) / len(questions)
        rows.append({"variant": variant, "recall": recall, "kept": kept,
                     "rejected": rejected, "accuracy": correct})


    with open("ablation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "recall", "kept", "rejected", "accuracy"])
        writer.writeheader()
        writer.writerows(rows)

    print("variant  recall@5   kept   rejected   accuracy")
    for row in rows:
        print(f"  {row['variant']:<5}  {row['recall']:6.1%}   {row['kept']:4.1%}    {row['rejected']:5.1%}     {row['accuracy']:6.1%}")
    print(f"\nWrote ablation.csv | your usage: {hw4.USAGE.summary()} | generator: {hw4.GENERATOR_USAGE.summary()}")


if __name__ == "__main__":
    main()
