# Submission Package for Computational Geosciences (Springer)

This folder contains the complete, flat, compilation-verified submission package prepared with the official Springer Nature LaTeX template (`sn-jnl.cls`, December 2024 release) using the journal's recommended two-column `[iicol]` layout and numbered square-bracket reference style (`sn-mathphys-num.bst`).

## Files Ready for Portal Upload (SNAPP / Editorial Manager)

1. **Main Manuscript Source Archive**: `manuscript_source_bundle.zip` (flat zip containing `manuscript.tex`, `sn-jnl.cls`, `sn-mathphys-num.bst`, `references.bib`, and vector figures `Fig1.pdf` through `Fig6.pdf` with zero subfolders and zero non-ASCII characters).
2. **Compiled Reference PDF**: `manuscript.pdf` (18 pages, verified zero errors, zero overfull boxes, zero missing citations).
3. **Electronic Supplementary Material (Online Resource 1)**: `ESM_1.pdf` (5 pages, containing journal title, article title, all author names, corresponding author email, Sections S1 to S3, Tables S1 and S2, Figure S1, and numbered references).
4. **Graphical Abstract**: `Graphical_Abstract.pdf` (vector overview of the five-stage differentiable OED pipeline and verified numerical and empirical benchmarks).
5. **Highlights**: `Highlights.txt` (5 items, each 73 to 84 characters, within the 85-character guideline).

## Final Pre-Click Author Actions

- Replace the two remaining placeholder co-author ORCIDs (`0000-0000-0000-0002` for Samantha Chan Teng Wei and `0000-0000-0000-0003` for Kim Siang Khaw) in `manuscript.tex` with their real 16-digit ORCIDs, then re-zip `manuscript_source_bundle.zip` before uploading. Evan Lim Hong Yan (`0009-0002-2011-8076`, `evanlim804@gmail.com`) and Junyi Chai (`0009-0009-5527-6403`, `junyi.chai0725@gmail.com`) are already entered.
- Review and confirm the `Author Contributions`, `Use of Generative AI`, and all 53 citations with every co-author prior to submission.
- Enter the four verified MSC2020 classification codes (`62K05`, `86A22`, `65K10`, `60G60`), Author Contributions (CRediT), Funding, and Competing Interests in the Springer Nature submission portal metadata fields (the portal uses interface entries for final publication).
- Verify on GitHub that `https://github.com/Evan-Lim/DiffMuOED` is set to **Public** with release tag `v1.0.0` visible.
