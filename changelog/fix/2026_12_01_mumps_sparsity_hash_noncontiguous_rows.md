PR: #536

- Fix [distributed MUMPS pattern hashing](https://github.com/luca-heltai/immersx/pull/536) for noncontiguous row ownership by iterating each owned row's stored entries without crossing row boundaries.
