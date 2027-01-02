# Eligibility ordering

This is prospective workflow guidance. It does not reopen or authorize the closed `count-unigram-committed256` study. Its [closeout](../studies/count-unigram-committed256/eligibility-closeout.json) records the observed order violation, withheld approval, retired reservations and no retry.

## Separate environmental checks from eligibility

Environmental checks may run before an attempt claim only when they have no experiment-selection inputs. They may inspect process availability, resource limits, executable/toolchain versions, and frozen code integrity. They must not read the assignment ledger, external experiment register, corpus, tokenizer, weights, candidate selectors, seed inventory, or data-derived identities. Do not call these checks an eligibility preflight if they read any selection inputs.

Eligibility begins with one exclusive, durable attempt record. The record must be created with create-if-absent semantics and flushed before any protected read. If it already exists, stop immediately without reading a protected source. After a successful claim, read the assignment ledger and external register, then the corpus and tokenizer as required by the frozen eligibility contract. Record the order in a synthetic test before any future protocol can authorize actual eligibility.

## Shared runner and regression boundary

[`tools/eligibility_runner.py`](../tools/eligibility_runner.py) implements the reusable one-shot ordering used by future study code. It has no study-specific paths or imports. It checks only named environment variables before attempting an exclusive claim, flushes and syncs the claim and its parent directory, then invokes inventory and selection callbacks in that order. A failed inventory or selection leaves the claim in place, so the attempt cannot be repeated. The synthetic tests in [`tools/test_eligibility_runner.py`](../tools/test_eligibility_runner.py) exercise concurrency, duplicate claims, invalid and interrupted reads, environment failure, durability, and source order using temporary local files.

`tools/test_committed_split.py` retains a regression documenting the closed implementation's historical read-before-claim defect. Its prospective ordering cases now invoke the shared runner. This change does not repair or rerun the closed study's measured driver, authorize another study, or alter its frozen evidence.

Seed `78101` was used for a permutation of synthetic documents in a control, not for a real model. No retrospective credit follows, and complete reserved-seed isolation is not established.

## Q4 and Q7 scope

Original Q4 seed identifiers 1200–1319 are available. The Q4 implementation remains missing: the S10 generator and ID-to-world mapping, retention definition, relation records, and baselines are not supplied. Identifier availability does not resolve those missing definitions or establish real-world evidence. The external register's Q4 row remains blocked. No corpus was inspected for this note.

Q7 is a validation question requiring the registered weights, fixed bit budget and unseen-sequence evaluation. It is separate from Q5 performance, which requires a prospective performance protocol and measured evidence. A Q7 validation result does not establish Q5 performance.
