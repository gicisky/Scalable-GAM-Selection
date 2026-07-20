# Third-party source record

## GRACES

- Paper: Chen, Weiss, and Liu, *Bioinformatics* 39(4), 2023, btad135.
- DOI: https://doi.org/10.1093/bioinformatics/btad135
- Official repository: https://github.com/canc1993/graces
- Local source: `third_party/graces_official/GRACES.py`
- License: MIT; preserved in `third_party/graces_official/LICENSE`.
- Retrieved: 2026-07-19 from the official GitHub codeload endpoint.
- Runtime dependency installed locally: torch-geometric 2.8.0.

## MEL

- Paper: Wang et al., *IEEE Transactions on Knowledge and Data Engineering*,
  2024.
- DOI: https://doi.org/10.1109/TKDE.2024.3366333
- Official repository: https://github.com/wangxb96/MEL
- Expected local path after author-side retrieval: `third_party/MEL_official/MEL_Python/MEL.py`.
- The file was downloaded manually from the official repository on 2026-07-19.
- SHA-256: `9521ac3730bd4780932a1ea9bd5cc488f70b2375d4dffec3cdf3a859c3592516`.
- The downloaded file passed Python AST parsing and matched the retained experiment-time source
  byte-for-byte. The runner imports `jMultiTaskPSO` directly and changes neither
  its encoding nor its optimization updates.
- No explicit top-level license was observed in the recovered repository
  material. The release therefore distributes the adapter and retrieval
  instructions, but not the MEL source itself.
