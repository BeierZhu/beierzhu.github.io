---
name: Kramdown display math in blog posts
description: Why multi-line $$ formulas in the English blog posts rendered small and inline, and the authoring rule that avoids it
---
A multi-line `$$ ... $$` block is only rendered as centered display math when it sits in its own paragraph, with a blank line before and after. If it touches a text line, kramdown turns it into inline math, and MathJax draws it small and cramped inside the sentence.

**Why:** the three English posts (least squares, influence function, concentration on the simplex) had dozens of display formulas glued to neighbouring text lines. The user reported the formulas looked strange.

**How to apply:** when writing or editing a post, keep blank lines around every `$$` block, including inside lists (keep the list indent). Use single-line `$$...$$` only for inline math. A single `$...$` is not enabled in the MathJax config and shows as raw text. Check the built HTML for `\(...\)` containing a newline; there should be none.
