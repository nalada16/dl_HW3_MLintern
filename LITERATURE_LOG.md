# Literature Log — citation-chain graph (autoresearch/mandatory-lit)

Cumulative record of every paper visited by the mandatory Step 0 literature
search (see `program.md`). Each new Step 0 call MUST read the most recent
entries here before searching, so the chain extends the graph instead of
re-discovering the same techniques.

## Columns

- **paper_id**: arXiv ID (e.g. `2012.12877`) or URL (Semantic Scholar / GitHub)
- **title**: paper/repo title
- **found_via**: `seed search` (new chain root) or `cites:<parent_paper_id>` (followed a citation/reference edge from parent)
- **hop_depth**: 0 for a seed paper, parent's hop_depth+1 for a citation
- **relevance**: high / medium / low — fit for <250K-300K param ViT, CIFAR-10, 10 epochs, no augmentation, no pretraining
- **techniques_extracted**: short description of mechanistic change(s) worth considering
- **tried_at_exp**: experiment commit/number if a technique from this paper was tried (blank if not yet)
- **outcome**: keep / discard / not-yet-tried (blank if not yet)

## Log

| paper_id | title | found_via | hop_depth | relevance | techniques_extracted | tried_at_exp | outcome |
|----------|-------|-----------|-----------|-----------|----------------------|--------------|---------|
