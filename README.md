# ScholarAgent

**A multi-agent research assistant that turns a research question into a literature review where every claim is traced back to a real passage in a real paper.**

Five specialized agents share one typed state: a planner, a searcher, a reader, a writer and a verifier. They reach paper databases through an MCP server, so the same tools also work from any MCP client (an IDE, a chat assistant).

```mermaid
flowchart LR
    Q[Research question] --> P[Planner agent<br/>sub-questions]
    P --> S[Search agent<br/>arXiv · Semantic Scholar]
    S -->|citation graph| S
    S --> R[Reader agent<br/>PDF → passages]
    R --> V[(Vector store<br/>evidence passages)]
    V --> W[Writer agent<br/>skill: literature-review]
    W --> X[Verifier agent<br/>claim ↔ passage]
    X -->|unsupported claims| P
    X --> O[review.md · review.tex · references.bib · trace.json]
    subgraph MCP server
      T1[search_papers]
      T2[get_references]
      T3[fetch_full_text]
    end
    S -.-> T1 & T2
    R -.-> T3
```

## How it works

1. **Planner** splits the question into 2–5 searchable sub-questions.
2. **Searcher** queries arXiv and Semantic Scholar through MCP tools, ranks hits by relevance and citations, and follows the strongest paper's references (the citation graph) to find foundational work.
3. **Reader** downloads each PDF, splits it into overlapping passages with page numbers, and indexes them in a vector store. If a PDF is unavailable it falls back to the abstract.
4. **Writer** retrieves the best passages per sub-question and writes the review using a **skill**, a Markdown playbook loaded on demand (`literature-review` or `method-comparison`, picked from the question). Claims without a citation are dropped.
5. **Verifier** checks each claim against the passages it cites and removes anything it cannot trace back. An optional LLM judge (`--llm-judge`) gives a second opinion.
6. Rejected claims go back to the planner as new sub-questions. The loop repeats until everything is supported or the round limit is reached.

Every agent step is recorded in `trace.json`, so you can see which agent made which decision.

## Quick start

```bash
pip install -e ".[dev]"

# Any OpenAI-compatible endpoint: OpenAI, vLLM, Ollama, LM Studio…
export LLM_BASE_URL=https://api.openai.com/v1
export LLM_API_KEY=sk-...
export LLM_MODEL=gpt-4o-mini

scholaragent "How do parameter-efficient fine-tuning methods compare to full fine-tuning?" --latex
```

Output goes to `output/`: `review.md`, `trace.json`, and with `--latex` also `review.tex` and `references.bib`.

A local model works too, e.g. with Ollama:

```bash
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.1
```

### Use the tools from another MCP client

```bash
scholaragent-mcp   # stdio MCP server with search_papers, get_references, fetch_full_text
```

## Project layout

| Path | What it is |
|---|---|
| `src/scholaragent/state.py` | Typed shared state: sub-questions, papers, claims, trace |
| `src/scholaragent/agents.py` | Planner, Searcher, Reader, Writer, Verifier |
| `src/scholaragent/orchestrator.py` | The plan → search → read → write → verify loop |
| `src/scholaragent/mcp_server.py` | MCP server exposing the paper tools |
| `src/scholaragent/tools.py` | MCP client used by the agents, plus an offline fake for tests |
| `src/scholaragent/sources.py` | arXiv, Semantic Scholar and PDF clients |
| `src/scholaragent/store.py` | Hashed TF-IDF vector store (no GPU or embedding API needed) |
| `src/scholaragent/skills/` | Skill playbooks loaded on demand |
| `src/scholaragent/export.py` | Markdown, LaTeX/BibTeX and trace export |

## Tests

```bash
pytest
```

The tests run offline with a scripted LLM and fake paper tools. They cover retrieval, skill selection, the verifier, the full multi-round loop, export, and the real MCP server over stdio.

## Design choices

- **Typed shared state, not agent chat.** Runs are reproducible and easy to debug.
- **Tools behind MCP.** Agents and other clients share one tool implementation.
- **Skills on demand.** The writer only loads the playbook it needs, keeping its context small.
- **Verification is mechanical first.** A claim must share most of its content words with a cited passage. An LLM judge is optional on top.
- **Model-agnostic.** Any OpenAI-compatible endpoint, hosted or local.

## License

MIT
