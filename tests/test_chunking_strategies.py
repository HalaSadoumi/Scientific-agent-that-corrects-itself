from agent.ingestion.pipeline import ExtractedPage, chunk_pages_strategy
from agent.retrieval.benchmark import _score_query
from agent.retrieval.classic import tfidf_search


def test_sentence_chunking_keeps_short_sentences_together() -> None:
    page = ExtractedPage(3, "Radial velocity detects motion. Transit photometry measures dimming.")
    chunks = chunk_pages_strategy((page,), size=100, overlap=10, strategy="sentence")
    assert len(chunks) == 1
    assert chunks[0].page == 3
    assert "Radial velocity detects motion." in chunks[0].text
    assert "Transit photometry measures dimming." in chunks[0].text


def test_paragraph_strategy_preserves_paragraph_units() -> None:
    page = ExtractedPage(1, "First method paragraph.\n\nSecond result paragraph.")
    chunks = chunk_pages_strategy((page,), size=100, overlap=0, strategy="paragraph")
    assert len(chunks) == 1
    assert "First method paragraph." in chunks[0].text
    assert "Second result paragraph." in chunks[0].text


def test_recall_mrr_and_ndcg_use_passage_judgments() -> None:
    hits = [
        {"filename": "paper.pdf", "page": 2, "text": "Irrelevant passage."},
        {"filename": "paper.pdf", "page": 2, "text": "The transit method measures dimming."},
    ]
    relevant = [{"document": "paper.pdf", "page": 2, "contains": "transit method"}]
    assert _score_query(hits, relevant, 5) == (1.0, 0.5, 0.6309297535714575)


def test_tfidf_ranks_term_matched_passage() -> None:
    chunks = [
        {"filename": "a.txt", "text": "A planet transits its star.", "page": 1},
        {"filename": "b.txt", "text": "Radial velocity traces stellar motion.", "page": 1},
    ]
    hits = tfidf_search("planet transits star", chunks, 2)
    assert hits[0]["filename"] == "a.txt"
    assert hits[0]["score"] > 0
