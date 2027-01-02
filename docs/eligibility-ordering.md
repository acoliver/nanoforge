# Eligibility ordering

This is prospective workflow guidance. It does not reopen or authorize the closed `count-unigram-committed256` study. Its [closeout](../studies/count-unigram-committed256/eligibility-closeout.json) records the observed order violation, withheld approval, retired reservations and no retry.

## Separate environmental checks from eligibility

Environmental checks may run before an attempt claim only when they have no experiment-selection inputs. They may inspect process availability, resource limits, executable/toolchain versions, and frozen code integrity. They must not read the assignment ledger, external experiment register, corpus, tokenizer, weights, candidate selectors, seed inventory, or data-derived identities. Do not call these checks an eligibility preflight if they read any selection inputs.

Eligibility begins with one exclusive, durable attempt record. The record must be created with create-if-absent semantics and flushed before any protected read. If it already exists, stop immediately without reading a protected source. After a successful claim, read the assignment ledger and external register, then the corpus and tokenizer as required by the frozen eligibility contract. Record the order in a synthetic test before any future protocol can authorize actual eligibility.

## Regression fixture boundary

`tools/test_committed_split.py` uses mocks to reproduce the closed study's actual ordering: the existing prerequisite function reads the ledger and external register before `_claim_attempt`. No study data is opened. Separate synthetic fixtures demonstrate the intended future order and verify a duplicate claim leaves all protected-read events absent. These tests document the defect and target contract; they are not evidence that the production eligibility implementation has been repaired or that a study is authorized.

The reserved seed `78101` was used for a permutation of synthetic documents in a control, not for a real model. No retrospective credit follows, and complete reserved-seed isolation is not established.

## Q4 and Q7 scope

The current NanoForge repository has no Q4 handoff text. The external register's Q4 row remains blocked pending the S10 generator, original seeds, retention definition and baselines. Archived seed IDs 1200–1319 are available as identifiers, but archive metadata does not supply the generator and ID-to-world mapping, a retention definition, or relation records. The archive documentation describes 120 synthetic worlds; identifier availability does not resolve those missing definitions or establish real-world evidence. No corpus was inspected for this note.

Q7 is a validation question requiring the registered weights, fixed bit budget and unseen-sequence evaluation. It is separate from Q5 performance, which requires a prospective performance protocol and measured evidence. A Q7 validation result does not establish Q5 performance.
