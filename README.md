# Guess & Check Plus (GC+) Codes

This repository contains Python implementations and experiments for **Guess & Check Plus (GC+) codes**, a family of systematic short blocklength codes designed to correct random **edit errors** (deletions, insertions, and substitutions). GC+ codes are motivated by the requirements of **DNA data storage**, where short DNA sequences (oligos) must be robust to noise introduced during synthesis, storage, and sequencing.

The source accompanies the paper:

> Serge Kas Hanna, *GC+ Code: A Systematic Short Blocklength Code for Correcting Random Edit Errors in DNA Storage*, under review.  
> [arXiv preprint](https://arxiv.org/abs/2402.01244)

---

## Features
- **Binary GC+ implementation**  
  Encoding, decoding, and performance analysis under i.i.d. and localized edit errors.
- **DNA GC+ implementation**  
  Integration into a DNA storage pipeline with binary-to-quaternary mapping, outer Reed–Solomon codes, and edit error channels.
- **Check-parity code**  
  Construction, verification and lookup decoding of the short code that protects the check parities (`check_parity_code.py`).
- **Theoretical analysis**  
  Evaluation of decoding error probabilities using analytical expressions, including an approximation of the residual term of Theorem 1 (`GCP_residual.py`).
- **Simulation scripts**  
  Reproduce the results in the paper for frame error rate (FER) vs. edit probability and localized errors.

---

## Repository Structure
```
src/
 ├── GCP binary/              # Binary-domain GC+ code
 │   ├── GCP_Encode_binary.py
 │   ├── GCP_Decode_binary.py
 │   ├── GCP_theoretical_binary.py
 │   ├── GCP_residual.py          # residual-term approximation (Appendix)
 │   ├── check_parity_code.py     # check-parity code: construction, verification, decoding
 │   ├── codebook_binary.txt      # (21,7) check-parity codebook, t_check = 2
 │   ├── preCompute_Patterns.py   # offset patterns of the general search, in decoding order
 │   ├── binary_channel.py
 │   ├── burst_patterns.py
 │   ├── main_FERvsPe_binary.py
 │   └── main_FERvsW_localized_binary.py
 │
 └── GCP dna/                 # DNA-domain GC+ code
     ├── GCP_Encode_DNA.py
     ├── GCP_Decode_DNA.py
     ├── GCP_theoretical_DNA.py
     ├── GCP_residual.py
     ├── check_parity_code.py
     ├── codebook_DNA.txt         # (13,4) quaternary check-parity codebook, t_check = 2
     ├── preCompute_Patterns.py
     ├── DNA_channel.py
     ├── Outer_Encode.py      # Outer Reed–Solomon layer
     ├── main_FERvsPe_DNA.py
     ├── main_FERvsW_localized_DNA.py
     └── main_Inner+Outer.py
```

---

## Offset pattern order
For a global offset `Δ`, the general search tests the offset patterns of `preCompute_Patterns.py` in
the following order: increasing L1-norm, then increasing number of non-zero entries, then patterns
with a non-zero last entry before patterns with a zero last entry. Patterns with the same support are
tested consecutively. The first guess consistent with the check parities is accepted (`opt = False`).
The residual-term approximation in `GCP_residual.py` only assumes that, within each group of equal
L1-norm and number of non-zero entries, patterns with a non-zero last entry are tested first.

---

## Check-parity code
The `c2*l` check-parity bits select a codeword of a short codebook (`codebook_binary.txt`: 128 binary
words of length 21; `codebook_DNA.txt`: 256 quaternary words of length 13), which is appended at the
end of the GC+ codeword.

For a codeword `c`, let `W(c)` be the set of all windows of length `n_check` that the decoder can read
when `c` is sent and at most `t_check = 2` of its symbols are edited (each edited symbol deleted,
substituted, or preceded by an inserted symbol, as in the channel functions), with arbitrary preceding
symbols filling the window when the edited codeword is shorter than `n_check`. The codebooks satisfy

    W(c) and W(c') are disjoint for all distinct codewords c, c',

so the check parities are always recovered when at most `t_check` edits hit the check-parity region.
The decoder returns the codeword whose window set contains the received window (lookup in a sorted
table of window keys, built once and cached next to the module); if no window set contains it, it
returns the codeword closest in Levenshtein distance.

Construct or verify a codebook (run from the corresponding folder):
```bash
python check_parity_code.py construct --n 21 --alphabet 01   --size 128 --t 2 --seed 2 --out codebook_binary.txt
python check_parity_code.py construct --n 13 --alphabet ACGT --size 256 --t 2 --seed 2 --out codebook_DNA.txt
python check_parity_code.py verify --codebook codebook_binary.txt --alphabet 01 --t 2
```

---

## Installation
```bash
git clone https://github.com/your-username/GCP.git
cd GCP
pip install -r requirements.txt
```

---

## Usage
### Binary simulations
Run frame error rate experiments under i.i.d. edits:
```bash
python src/GCP\ binary/main_FERvsPe_binary.py
```

Run localized edit experiments:
```bash
python src/GCP\ binary/main_FERvsW_localized_binary.py
```

### DNA simulations
Run quaternary-domain experiments:
```bash
python src/GCP\ dna/main_FERvsPe_DNA.py
```

Run end-to-end inner + outer code simulations:
```bash
python src/GCP\ dna/main_Inner+Outer.py
```

---

## Citation
If you use this code in your research, please cite:
```bibtex
@article{kas2025gcplus,
  author    = {Serge Kas Hanna},
  title     = {GC+ Code: A Systematic Short Blocklength Code for Correcting Random Edit Errors in DNA Storage},
  journal   = {arXiv preprint arXiv:2402.01244},
  year      = {2025},
}
```

---

## License
MIT License. See [LICENSE](LICENSE) for details.
