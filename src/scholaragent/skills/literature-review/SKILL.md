---
name: literature-review
description: "Write a structured literature review from evidence passages. Use for: survey, literature review, state of the art, related work."
---

# Literature review

Write a review that answers the research question using ONLY the evidence
passages you are given.

## Structure

1. One section per sub-question, in the order given. Use the sub-question,
   rephrased as a short noun phrase, as the heading.
2. Each section holds 2–5 claims. A claim is one sentence that states a
   finding, a method or a limitation.
3. Every claim cites at least one passage id from the evidence, e.g. "p3".
   Cite the passage that contains the words you rely on.

## Rules

- Never state anything the cited passage does not say. Paraphrase closely;
  reuse its key terms so a reviewer can find the support.
- If the evidence for a sub-question is thin, write fewer claims. Do not pad.
- Put methods that the evidence lets you compare into `comparison`
  (method, idea, strength, weakness), each field taken from the evidence.
- List gaps the evidence itself mentions in `open_problems`.

## Output

{"sections": [{"heading": "...", "claims": [{"text": "...", "citations": ["p1"]}]}],
 "comparison": [{"method": "...", "idea": "...", "strength": "...", "weakness": "..."}],
 "open_problems": ["..."]}
