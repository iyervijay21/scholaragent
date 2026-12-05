---
name: method-comparison
description: "Compare specific methods side by side. Use for: X vs Y, compare approaches, which method is better, trade-offs."
---

# Method comparison

Answer a question that pits two or more methods against each other.

## Structure

1. A short section per method: what it does and where it is strong, each
   claim citing a passage id.
2. A final section "Trade-offs" with claims that contrast the methods, each
   citing passages for both sides where the evidence allows.
3. Fill `comparison` with one row per method.

## Rules

- Only compare on dimensions the evidence covers (accuracy, cost, data
  needs, robustness…). Do not invent numbers.
- Every claim cites at least one passage id.

## Output

{"sections": [{"heading": "...", "claims": [{"text": "...", "citations": ["p1"]}]}],
 "comparison": [{"method": "...", "idea": "...", "strength": "...", "weakness": "..."}],
 "open_problems": []}
