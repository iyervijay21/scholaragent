from scholaragent.agents import Verifier
from scholaragent.state import Claim, Passage, ResearchState, Section
from scholaragent.store import VectorStore


def make_store():
    store = VectorStore()
    store.add(Passage("p1", "arxiv:1", "LoRA freezes the pretrained weights and injects trainable low-rank matrices."))
    return store


def test_supported_claim_is_kept():
    state = ResearchState("q", sections=[Section("s", [Claim("LoRA freezes pretrained weights and injects low-rank matrices.", ["p1"])])])
    rejected = Verifier(make_store()).verify(state)
    assert rejected == []
    assert state.all_claims()[0].supported is True


def test_unsupported_claim_is_removed():
    claim = Claim("LoRA doubles inference latency on mobile phones.", ["p1"])
    state = ResearchState("q", sections=[Section("s", [claim])])
    rejected = Verifier(make_store()).verify(state)
    assert rejected == [claim]
    assert state.sections == []
    assert state.rejected_claims == [claim]


def test_citation_to_missing_passage_is_rejected():
    state = ResearchState("q", sections=[Section("s", [Claim("LoRA freezes pretrained weights.", ["p99"])])])
    assert len(Verifier(make_store()).verify(state)) == 1


def test_llm_judge_can_veto():
    from scholaragent.llm import ScriptedLLM

    judge = ScriptedLLM({"verifier": [{"supported": False, "reason": "overstated"}]})
    state = ResearchState("q", sections=[Section("s", [Claim("LoRA freezes pretrained weights and injects low-rank matrices.", ["p1"])])])
    assert len(Verifier(make_store(), llm=judge).verify(state)) == 1
