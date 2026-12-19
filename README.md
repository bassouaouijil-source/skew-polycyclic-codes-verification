# Verification scripts

Self-contained Python 3 (≥ 3.8) scripts; no external packages are required.

|File|Purpose|
|-|-|
|`ff.py`|Finite fields GF(p^k) modulo Conway polynomials (so "ζ = z" is reproducible), RREF linear algebra, skew polynomial arithmetic in F\[x;θ] with right division.|
|`ringK.py`|Codes over K = F + wF (w² = 0): the skew polycyclic shift, closure, **exhaustive** enumeration of invariant K-submodules, residue/torsion codes, Euclidean duals, the Gray map ψ, and the triples (g₁, g₂, η) of Theorem 3.1.|
|`verify\_classification.py`|Sections 3–6: classification, counting (Prop. 3.4, closed formula Prop. 3.5 for θ = id), Res/Tor of duals, ρ†-invariance, self-duality (Thm 5.5), LCD (Thm 6.1), Gray bounds (Thm 4.2), and, in characteristic 2, ψ(C^⊥) = ψ(C)^⊥ and LCD-preservation. Prints the tables of Examples 3.6–3.8 and 5.6.|
|`verify\_fields.py`|Sections 4.1 and 7–8: θ-cyclicity and MDS property (all r-column subsets), skew orders and locator sets over F\_{Q²}, the exact Hermitian threshold ⌊d/2⌋ for **every** ζ ∉ F\_Q (Q = 2,3,4,5,7,8,9,11,13), Prop. 7.7 (orbits), Thm 4.4 (all duality-preserving Gray maps for q = 2,3,4,5,7,9), and Example 7.10 for **all** primitive ζ.|



## How to run

```
cd scripts
python3 verify\_classification.py   # about 15 s
python3 verify\_fields.py           # about 5 s
```

Each script ends with `All assertions passed.`; any failed check raises an `AssertionError`.

## Method for exhaustive enumeration

Starting from the zero code, every code found is enlarged by every vector of K^n and closed under multiplication by w and under the shift ρ\_{θ,b}. Every invariant submodule D is reached (adjoin the elements of D one at a time), so the enumeration is complete. Minimum distances in `verify\_fields.py` are computed as the least number of linearly dependent columns of a parity-check matrix.


