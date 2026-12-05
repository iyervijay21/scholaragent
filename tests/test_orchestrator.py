import re

from scholaragent.export import to_latex, to_markdown
from scholaragent.llm import ScriptedLLM
from scholaragent.orchestrator import run_research

QUESTION = "How do parameter-efficient fine-tuning methods reduce trainable parameters?"


def passage_id(prompt, words):
    """The [pN] id of the evidence line containing `words`."""
    return re.search(r"\[(p\d+)\][^\n]*" + re.escape(words), prompt).group(1)


def writer_reply(claims):
    return {"sections": [{"heading": "Low-rank adaptation", "claims": claims}],
            "comparison": [{"method": "LoRA", "idea": "low-rank matrices", "strength": "no extra latency", "weakness": "rank choice"}],
            "open_problems": ["choosing the rank"]}


async def test_full_run_produces_only_verified_claims(tools):
    llm = ScriptedLLM({
        "planner": [{"sub_questions": ["low-rank adaptation trainable parameters", "adapter modules pretrained network"]}],
        "writer": [writer_reply([
            {"text": "LoRA freezes the pretrained model weights and injects trainable rank decomposition matrices.", "citations": ["p1"]},
            {"text": "Adapter modules add few trainable parameters per task while the network stays fixed.", "citations": ["p3"]},
            {"text": "This sentence has no citation at all.", "citations": []},
        ])],
    })
    state, store = await run_research(QUESTION, llm, tools, max_rounds=1)

    texts = [c.text for c in state.all_claims()]
    assert len(texts) == 2 and all(c.supported for c in state.all_claims())
    assert "This sentence has no citation at all." not in texts
    assert "fetch_full_text" in tools.calls and "get_references" in tools.calls
    assert {"arxiv:1", "arxiv:3"} <= set(state.papers)

    md = to_markdown(state, store)
    assert "## Low-rank adaptation" in md and "## References" in md and "[1]" in md
    body, bib = to_latex(state, store)
    assert "\\cite{" in body and "@misc{arxiv1" in bib


async def test_unsupported_claims_trigger_a_new_round(tools):
    llm = ScriptedLLM({
        "planner": [
            {"sub_questions": ["low-rank adaptation"]},
            {"sub_questions": ["quantized language models finetuning"]},
        ],
        "writer": [
            writer_reply([{"text": "LoRA makes models run on toasters.", "citations": ["p1"]}]),
            lambda prompt: writer_reply([{
                "text": "QLoRA finetunes 4-bit quantized language models with low-rank adapters.",
                "citations": [passage_id(prompt, "QLoRA finetunes")],
            }]),
        ],
    })
    state, store = await run_research(QUESTION, llm, tools, max_rounds=3)

    assert state.round == 2
    assert [q.text for q in state.sub_questions] == ["low-rank adaptation", "quantized language models finetuning"]
    assert [c.text for c in state.all_claims()] == ["QLoRA finetunes 4-bit quantized language models with low-rank adapters."]
    assert any(e.action == "replan" for e in state.trace)
