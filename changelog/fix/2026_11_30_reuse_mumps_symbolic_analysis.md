PR: #532

- Reuse [MUMPS symbolic analysis across IDA Jacobians](https://github.com/luca-heltai/immersx/pull/532) when the distributed sparse pattern and analysis settings are unchanged; reanalyze when either changes.
- Add a regression check that repeated factorization skips symbolic analysis but still factorizes each new matrix.
