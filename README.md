# Skew polycyclic codes over F_q + wF_q — verification scripts

Supplementary material for the paper:

> Bassou Aouijil, *Skew polycyclic codes over F_q + wF_q for a non-central
> defining polynomial: classification, duality and LCD codes, and θ-cyclic
> generalized Reed–Solomon codes*, submitted (2026).

Author: Bassou Aouijil, Faculty of Science and Technology,
Moulay Ismail University of Meknes, Errachidia, Morocco.

The scripts are self-contained (Python 3, no external packages) and reproduce
all computational checks reported in Section 10 of the paper. They are
consistency checks only: no proof in the paper depends on them.

## Contents
- `ff.py` – finite fields (Conway polynomials), linear algebra, skew polynomials
- `ringK.py` – codes over K = F_q + wF_q, exhaustive enumeration of invariant submodules
- `verify_classification.py` – Sections 3–6 (classification, counting, duality, LCD, Gray maps)
- `verify_fields.py` – Sections 4.1, 7–8 (θ-cyclic GRS codes, Hermitian threshold, Example 7.10)

## Usage
    python3 verify_classification.py   # ~15 s
    python3 verify_fields.py           # ~5 s

Each script ends with `All assertions passed.`

## Method for exhaustive enumeration
Starting from the zero code, every code found is enlarged by every vector of K^n
and closed under multiplication by w and under the shift ρ_{θ,b}. Every invariant
submodule D is reached (adjoin the elements of D one at a time), so the
enumeration is complete. Minimum distances in `verify_fields.py` are computed as
the least number of linearly dependent columns of a parity-check matrix.

## License
MIT
