# Citation and claim audit

Search date: 22 August 2026. The literature search used official Nature/ScienceDirect/NeurIPS/ACL/arXiv pages and structured bibliographic metadata where available. The requested Nature-citation helper was attempted for DOI export, but its batch DOI path terminated with an internal `all_errors` initialization error; the RIS file was therefore reconstructed manually from verified metadata and is marked for final author-side import checking.

| Ref. | Role in manuscript | Evidence checked | Support grade | Boundary |
|---:|---|---|---|---|
| 1 | Direct source dataset and original polycrystal magnetostriction GNN | Nature Portfolio publisher page and article abstract/methods | Strong support for dataset origin and original point-level task; not support for the present strict-split results | The present work re-audits and extends the evaluation; it does not attribute new results to Ref. 1 |
| 2 | Background on polycrystal GNN representations and mechanical-property prediction | Publisher metadata and abstract | Background/partial support | Different material property and loading task; do not use it as direct evidence for magnetostriction numbers |
| 3 | Background on anisotropic and loading-direction generalization | Publisher metadata and abstract | Background support | Different alloys and properties; supports motivation for OOD evaluation only |
| 4 | Background on scalable grain-level polycrystal prediction | arXiv metadata and abstract | Background support | Fatigue indicator parameters are not effective magnetostriction |
| 5 | Mathematical basis for permutation-invariant DeepSets control | NeurIPS paper page/PDF | Strong support for the set-model construction | Does not validate the present experimental result |
| 6 | Caution against treating raw attention as explanation | ACL metadata/arXiv abstract | Limiting/background support | NLP evidence; used only to motivate intervention-based validation and cautious wording |
| 7 | General graph explanation methodology | NeurIPS/arXiv metadata | Background support | Not used as evidence that this model's attention is faithful |

## Claims deliberately left uncited

- All numerical results in the manuscript are original results from this repository and are tied to local output directories and protocols rather than external citations.
- The orientation convention, proxy equation and split definitions are methods choices implemented in the repository; they should be cited to DREAM.3D or crystallographic references in the final submission if the authors want a domain-specific crystallography citation.
- Phase-field simulation details are inherited from the source dataset paper; no claim is made that the present model reproduces the full phase-field dynamics.

## Citation risks

1. Ref. 1 has an author correction. The final reference list should confirm whether the correction changes any statement quoted from the original article.
2. Ref. 4 is an arXiv preprint in the current bibliography. Replace it with the final journal record if a peer-reviewed version is available at submission time.
3. Ref. 7 is included only for context. It should not be used to imply that the present attention maps have been validated.
4. Author names, affiliations, funding, competing interests and data accession are missing and require author input.
