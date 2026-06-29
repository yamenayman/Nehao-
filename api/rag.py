"""RAG composer — retrieve → assemble → generate → cite → grounding check.

Grounding contract: when `answer` is not the empty-retrieval sentinel,
`len(citations) > 0` is required. Every cited `chunk_id` corresponds to
a chunk in the top-`k` retrieved from Weaviate.

Generator called with `do_sample=False` for reproducibility.
"""
import re
from typing import Tuple

PROMPT_TEMPLATE = """\
You are answering a recipe question using only the numbered sources below.
Write one full sentence in plain English describing the answer, then add the citation number in square brackets at the end, e.g. [1].
Never answer with only bracket numbers — always include the actual instructions in your own words.
If the sources do not contain the answer, say exactly: I cannot answer this from the available sources.

Example:
Sources:
[1] Slice the onions thinly before frying them in hot oil.
[2] Boil the pasta in salted water for eight minutes.
Question: How do I prepare onions?
Answer: Slice the onions thinly, then fry them in hot oil [1].

Sources:
{sources}

Question: {question}
Answer:"""

SENTINEL = "I cannot answer this from the available sources"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")
WORD_PATTERN = re.compile(r"[A-Za-z]{2,}")


def is_low_information_answer(answer: str) -> bool:
    """Detect answers like '[1]' or '[1]. [2].' that contain no real text."""
    without_citations = CITATION_PATTERN.sub("", answer)
    without_punctuation = re.sub(r"[\s\.,;:!\?\-—_()]+", "", without_citations)
    return not WORD_PATTERN.search(without_punctuation)


def source_sentence(text: str, max_chars: int = 240) -> str:
    """Create a grounded fallback answer from the best retrieved source."""
    compact = re.sub(r"\s+", " ", text).strip()
    sentence_match = re.match(r"(.+?[.!?])(?:\s|$)", compact)
    sentence = sentence_match.group(1) if sentence_match else compact

    if len(sentence) > max_chars:
        sentence = sentence[:max_chars].rsplit(" ", 1)[0].rstrip() + "."

    return sentence


def assemble_prompt(question: str, chunks: list[dict]) -> Tuple[str, dict[int, dict]]:
    """Number the retrieved chunks 1..k and substitute into the prompt template.

    Returns (prompt_str, {citation_index: chunk_dict}). Index starts at 1.
    """
    numbered: dict[int, dict] = {}
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        numbered[i] = chunk
        lines.append(f"[{i}] {chunk['text']}")
    sources = "\n".join(lines)
    return PROMPT_TEMPLATE.format(sources=sources, question=question), numbered


def extract_citations(answer: str, numbered: dict[int, dict]) -> list[dict]:
    """Pull [N]-style markers from `answer` and resolve to retrieved chunks.

    Returns one {"chunk_id", "score"} dict per unique resolvable index.
    """
    cited: list[dict] = []
    seen: set[int] = set()
    for match in CITATION_PATTERN.finditer(answer):
        idx = int(match.group(1))
        if idx in numbered and idx not in seen:
            seen.add(idx)
            chunk = numbered[idx]
            cited.append({"chunk_id": chunk["chunk_id"], "score": chunk["score"]})
    return cited


def compose_rag(question: str, embedder, weaviate_client, generator, k: int = 4) -> dict:
    """Run the four-stage RAG pipeline.

    Encodes the question via the externally-loaded sentence-transformers
    embedder and queries Weaviate with `with_near_vector`. The Weaviate
    class is `vectorizer=none`, so `with_near_text` would fail at
    runtime with `KeyError: 'data'`.

    Returns {"answer": str, "citations": list[dict], "confidence": float}.
    """
    vector = embedder.encode(question).tolist()
    raw_query = (
        weaviate_client.query.get("Chunk", ["chunk_id", "text"])
        .with_near_vector({"vector": vector})
        .with_limit(k)
        .with_additional(["distance"])
        .do()
    )
    retrieved = [
        {
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "score": 1.0 - c["_additional"]["distance"],
        }
        for c in raw_query["data"]["Get"]["Chunk"]
    ]
    retrieved = [r for r in retrieved if r["score"] >= 0.45]  # تجاهل المصادر الضعيفة
    if not retrieved:
        return {"answer": SENTINEL, "citations": [], "confidence": 0.0}

    prompt, numbered = assemble_prompt(question, retrieved)
    raw = generator(
        prompt,
        max_new_tokens=256,
        min_new_tokens=12,   # يمنع التوقف الفوري بعد توكن وحدة زي "[1]"
        do_sample=False,
    )[0]["generated_text"].strip()

    if is_low_information_answer(raw):
        raw = f"{source_sentence(retrieved[0]['text'])} [1]"

    citations = extract_citations(raw, numbered)
    if not citations:
        return {"answer": SENTINEL, "citations": [], "confidence": 0.0}

    confidence = sum(c["score"] for c in citations) / len(citations)
    confidence = max(0.0, min(1.0, confidence))
    return {"answer": raw, "citations": citations, "confidence": confidence}
