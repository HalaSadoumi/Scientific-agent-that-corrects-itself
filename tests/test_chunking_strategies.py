from agent.ingestion.pipeline import ExtractedPage, chunk_pages_strategy, chunk_pages_with_metadata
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


def test_sentence_overlap_and_offsets_preserve_the_source() -> None:
    first = "The models are consistent with observations of Jupiter."
    shared = "See Fig. 3 for T = 172.5 K."
    last = "The phase diagram of hydrogen and helium remains uncertain."
    text = " ".join((first, shared, last))
    chunks = chunk_pages_with_metadata((ExtractedPage(2, text),), 100, 35)
    assert [chunk.text for chunk in chunks] == [first + " " + shared, shared + " " + last]
    for chunk in chunks:
        assert text[chunk.start_offset : chunk.end_offset] == chunk.text
        assert chunk.kind == "equation"


def test_long_sentence_uses_whole_words_with_correct_offsets() -> None:
    text = "A short sentence. " + " ".join(f"measurement{i}" for i in range(40)) + ". End."
    chunks = chunk_pages_with_metadata((ExtractedPage(1, text),), 100, 20)
    assert chunks[-1].end_offset == len(text)
    for chunk in chunks:
        assert len(chunk.text) <= 100
        assert chunk.text == text[chunk.start_offset : chunk.end_offset]
        assert not chunk.start_offset or text[chunk.start_offset - 1] == " "
        assert chunk.end_offset == len(text) or text[chunk.end_offset] == " "
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert not text[previous.end_offset : current.start_offset].strip()
