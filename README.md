# Balanced translates for deterministic Subset Sum

A parameterized time bound with exponent 2/5 for distinct sums.

**Author:** Moshe Barak (ORCID 0009-0002-5772-2058)
**DOI:** [10.5281/zenodo.25759782](https://doi.org/10.5281/zenodo.25759782)
**License:** CC BY 4.0

Deterministic Subset Sum in bit-operation bound O*(min{2^{n/2}, N delta^2 C}), where m=floor(2n/5), N=2^m, delta measures distinct-sum deficiency on a block, and C counts distinct value-pair collisions. When all subset sums are distinct, the running time is O*(2^{2n/5}). An appendix, assuming the partial-match result of Li and Ye, gives an unrestricted deterministic bound O*(2^{0.4999951n}).

Draft completed 12 December 2026; published 29 December 2026 without changes to its claims. Related bounds in the same period: Salas (0.432838 distinct sums, 8 Dec 2026), Liu (0.4 distinct sums, 17 Dec 2026), Kostadinov (counting, 24 Dec 2026).

AI disclosure: ChatGPT was used to develop the proposed algorithm and proof and to draft the manuscript. Muse audited the draft and tested an independent implementation against brute force (13,120 exhaustive and 300 random/adversarial cases; see barak_test.py) before publication. Not peer reviewed.
