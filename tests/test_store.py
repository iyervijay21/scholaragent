from scholaragent.state import Passage
from scholaragent.store import VectorStore, chunk_text, tokenize


def test_tokenize_drops_stopwords():
    assert tokenize("The model is based on low-rank adapters") == ["model", "low-rank", "adapters"]


def test_chunk_text_overlaps():
    words = [f"w{i}" for i in range(250)]
    chunks = chunk_text(" ".join(words), words_per_chunk=100, overlap=20)
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert chunks[-1].split()[-1] == "w249"


def test_search_ranks_relevant_passage_first():
    store = VectorStore()
    store.add(Passage("p1", "a", "convolutional networks for image classification"))
    store.add(Passage("p2", "b", "low-rank adapters reduce trainable parameters in language models"))
    store.add(Passage("p3", "c", "reinforcement learning for robot control"))
    hits = store.search("trainable parameters of adapters", k=2)
    assert hits[0][0].id == "p2"


def test_search_can_filter_by_paper():
    store = VectorStore()
    store.add(Passage("p1", "a", "adapters adapters"))
    store.add(Passage("p2", "b", "adapters"))
    assert [p.id for p, _ in store.search("adapters", paper_ids={"b"})] == ["p2"]
