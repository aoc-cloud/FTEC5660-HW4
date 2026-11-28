# FTEC5660 Homework 4 — Retrieval for a RAG Assistant over Company Reports

Individual homework. This repo implements the retrieval half of a RAG assistant
that answers short equity-research questions from a library of annual reports,
earnings-call transcripts and broker research reports. The generator (a fixed
`deepseek-v4-flash` prompt) is provided; everything that decides what the
generator sees is written here.

**Run it** (Python 3.10+, a `DEEPSEEK_API_KEY` in `.env`):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 hw4.py --data-folder public_test        # the full pipeline -> results.csv
python3 ablation.py --data-folder public_test   # the Task 5 ablation -> ablation.csv
```

On `public_test` the full run scores **75/75** on the automatic tasks
(1.1: 8/8, 1.2: 7/7, 2.1: 5/5, 2.2: 10/10, 2.3: 15/15, 3: 10/10, 4: 20/20) in
~35 seconds and about $0.02 of DeepSeek tokens.

---

## Homework 4 solution

### Pipeline

```mermaid
flowchart LR
    HTML[corpus HTML docs] --> T2T[table_to_text<br/>tables -> labelled lines]
    T2T --> CH[chunk_document<br/>sections + tables, <=1500 chars,<br/>metadata: source/company/year/type]
    CH --> IDX[build_index<br/>BM25 over all chunks<br/>+ chunks grouped by company]
    Q[question] --> PQ[parse_query<br/>companies / fiscal year / doc type]
    PQ --> RET[retrieve<br/>filter -> BM25 -> abstention gates]
    IDX --> RET
    RET --> GEN[fixed generator] --> ANS[answer or NOT_FOUND]
```

The pipeline has three stages. **Parsing and chunking.** `table_to_text` turns
each HTML table into one line per table row of the form
`Revenue | 2025: 2,710.4 | 2024: 2,629.1`, with the caption (the unit) first and
section rows (`Assets`) kept, so every value stays attached to its row label and
column header. `chunk_document` walks each document in reading order, starts a
chunk at every heading, keeps each table as one chunk (long tables such as the
balance sheet are split at their section rows, every piece keeping the caption),
and splits long paragraphs at sentence boundaries. Every chunk carries the
metadata `source`, `company`, `fiscal_year` and `doc_type`, read from the
document's own heading/subtitle/title rather than the file name. While chunking,
the corpus's companies and brokers are registered for the query parser.

**Retrieval.** `build_index` makes one BM25 index over all chunks plus a
per-company map. `retrieve` parses the question (`parse_query`: companies are
capitalised phrases sharing a first word with a corpus company, brokers
excluded; `FY2024` and `31 December 2024` both parse to 2024; the doc type comes
from "earnings call" or rating/target-price/forecast/results-review keywords),
filters chunks by company, doc type and year (a year-*Y* figure lives in the
reports of fiscal years *Y* and *Y*+1), ranks the survivors with BM25 over
stemmed content words, and prefers reports of the question's own year so the
generator reads the right column. Comparison questions get the best two chunks
per company so both sides of the comparison are always present.

**Abstention.** The retrieval returns `[]` when (a) a company in the question
is not in the corpus, (b) the year is outside what any document covers, (c) a
keyword gate finds a content word of the question ("lobbying", "churn", a
segment name, ...) in none of the retrieved chunks, or (d) a final LLM check
confirms the passages do not actually contain what the question asks for.

### Ablation study

Starting from the naive RAG baseline of Tutorial 7 Section 2, one component is
changed at a time; every variant answers the same 60 public questions with the
real generator (`ablation.py`, numbers in `ablation.csv`).

| Variant | Change                                                                                      | recall@5 | kept | rejected | accuracy |
| ------- | ------------------------------------------------------------------------------------------- | -------- | ---- | -------- | -------- |
| B0      | naive RAG: `get_text()`, `RecursiveCharacterTextSplitter`, BM25 top-5, no parsing, never [] | 34.8%    | 100% | 0%       | 45.0%    |
| V1      | + `table_to_text`                                                                           | 34.8%    | 100% | 0%       | 50.0%    |
| V2      | + metadata filtering with `parse_query`                                                     | 78.3%    | 100% | 71.4%    | 86.7%    |
| V3      | + stemming tokeniser and content-word query                                                 | 97.8%    | 100% | 71.4%    | 98.3%    |
| V4      | + per-company retrieval for comparisons                                                     | 97.8%    | 100% | 71.4%    | 98.3%    |
| V5      | + prefer the question's own fiscal year                                                     | 100%     | 100% | 71.4%    | 100%     |
| V6      | + abstention: company/year rules and keyword gate                                           | 100%     | 100% | 100%     | 100%     |
| V7      | + LLM answerability check (the submitted system)                                            | 100%     | 100% | 100%     | 100%     |

Why each change helped:

- **B0 → V1 (tables).** Recall is flat: the splitter-based chunks already
  contained the tables' numbers, just scrambled into number streams. Accuracy
  rises 5 points because `Revenue | 2025: 2,710.4` lets the generator read a
  value with its year instead of guessing among a pile of numbers.
- **V1 → V2 (metadata filtering): +43.5 points of recall, the biggest step.**
  BM25 cannot tell *Northgate Robotics* from *Northgate Payments* apart (both
  contain "Northgate") and every report mentions both years, so the naive
  retriever returns look-alike chunks of the wrong company or year. Filtering on
  company, doc type and fiscal year removes the wrong passages before ranking.
  A side effect: questions about companies or years outside the corpus get no
  candidates at all, which already rejects 10 of the 14 unanswerable questions
  (rejected 0% → 71.4%).
- **V2 → V3 (tokeniser and query): +19.5 points.** The default whitespace
  tokeniser misses suffix variants ("borrowing" vs "borrowings", "employee" vs
  "employees"), and the raw question is a bad query: company names, years and
  boilerplate dilute the terms that discriminate inside an already-filtered
  candidate set. Light stemming plus a query of content words only (with a few
  synonyms, e.g. *forecast* → *estimate*) lets the metric words dominate.
- **V3 → V4 (per-company comparisons).** No change on the public set, because
  the merged top-5 already covered both companies in all 12 comparisons there.
  Taking the best two chunks per company is still the right structure: a single
  merged ranking fills all five slots with one company whenever that company's
  chunks score slightly better, and a comparison whose chunks come from only
  one side of the question is a miss.
- **V4 → V5 (prefer the question's own year): the last 2.2 points of recall,
  and accuracy 98.3% → 100%.** The remaining miss (q022) retrieved the FY2025
  report's prior-year column for one company; preferring documents whose fiscal
  year equals the question's year fixes the miss and also stops the generator
  from reading the wrong column of a two-year table.
- **V5 → V6 (abstention): rejected 71.4% → 100%.** The four remaining
  unanswerables ask for figures that are not disclosed anywhere (lobbying
  expenses, carbon offset purchases, largest single customer, churn rate).
  Company/year rules plus the keyword gate reject them deterministically, so
  the generator is never shown a plausible-looking wrong number.
- **V6 → V7 (LLM check).** Identical numbers on the public set, whose 14
  unanswerable questions the deterministic gates already catch. The LLM check
  covers the case the keyword gate cannot express: a question whose content
  words all appear in the passages but whose answer is still absent (the report
  mentions the item, but not for the asked year). The model reads the passages
  and decides whether the requested item is really there.

### Error analysis

Every automatic task scores 100% on the public set, so this section covers the
error modes the ablation removed, and the failure modes that remain possible on
the private set.

*Errors the pipeline eliminated.* (1) **Look-alike retrieval** (B0's recall
shortfall): chunks about the wrong company sharing a name fragment, or the
wrong year, were the dominant failure; metadata filtering (V2) removes them
before ranking. (2) **Column confusion**: with a two-year table in front of it,
the generator occasionally picked the prior-year column; preferring the
report of the question's own year (V5) makes the right column the prominent
one, and the public accuracy became 100%. (3) **Vocabulary mismatches**: the
reports say "estimate" where the question says "forecast", "Headquarters:"
where the question says "city" — synonyms in the gate and query prevent these
from being treated as absent or irrelevant. (4) **Happily answering the
unanswerable**: questions about undisclosed figures otherwise retrieve a
plausible chunk and tempt the generator; the keyword gate plus the LLM check
return `[]` instead.

*Residual risks on the private set.* (1) The keyword gate only rejects. If a
question's metric word never appears in its retrieved chunks (new wording the
synonym list does not cover), an answerable question is returned empty; the LLM
check is the backstop. (2) `parse_query` recognises companies by sharing a
first word with a corpus company; if the private set's decoy names differ
more strongly, a company could be mis-parsed, and both filtering and
abstention inherit the error. (3) When a report names both an old and a new
CFO in one chunk, the generator must pick the current one; this is the reading
task with the least structural support in the retrieved context. (4) The LLM
answerability check is a probabilistic gate: a wrong "NO" rejects an answerable
question (none on the public set).

---

## Reflection

*Imagine that ten years from now, everyone has access to powerful personal AI
agents capable of writing, programming, conducting research, managing
businesses, and making sophisticated decisions.*

**What kind of person would I want to be in that world?**

A person with taste and judgment, not just output. When execution is free, the
scarce things are knowing what is worth doing, and caring enough to see it done
well. I would want to be someone who sets the direction rather than someone who
runs faster along a direction someone else set — and someone whose word still
means something, because the agent only ever amplifies what its user already
decides.

**Which of my current ambitions would still matter?**

The ambition to explain complex things clearly and make useful things work. AI
makes "making" cheaper, but "what's worth doing, for whom, and how good is good
enough" actually becomes more valuable. When I work on a product, article, or
tool, AI does not make the work meaningless — it makes the question "Whose
problem am I solving?" more critical.

**What would I want to be known for, beyond productivity and professional
achievements?**

For being useful in moments that have no deliverable: the friend who shows up,
the teammate who makes the room calmer, the person who tells the truth when it
is inconvenient. None of these produces a metric, and none of them can be
delegated.

**What am I willing to struggle for, even when an AI agent could make the
struggle unnecessary?**

Understanding. I don't want to just "know how to use" a system; I want to know
why it works that way, where the boundaries are, and when it will deceive me.
If I outsource the learning, I lose the standing to criticise what the AI
produces. I'm willing to spend time to "truly understand," even if AI can give
me an answer in three seconds.

**What skills, qualities or experiences would still make me valuable?**

Judgment about what is true, taste about what is good, and the experience of
having been wrong in expensive ways. Also the patience to read a primary source
instead of a summary, and the willingness to be accountable for a decision an
agent merely executed.

**If my value is no longer determined primarily by what I can do, how will I
define who I am?**

By what I choose to be responsible for. An agent can do the work, but only I
can own the outcome. I would rather be defined by the small number of
commitments I keep than by the large number of tasks I complete.

**What should I start doing differently tomorrow?**

Set aside time each day for tasks that can't be delegated: reading the original
material, thinking it over before asking the AI, writing down the reasoning.
And—saying no to something I just want to "finish," making space for something
I want to "truly understand."


