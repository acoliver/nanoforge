# Retrospective: neighbor-fit fresh window

## Forecast and observation

The prior was +0.001 BPB and the frozen forecast remained +0.001 BPB, below the +0.005 threshold. The valid measurement was -0.034683738 BPB, a directional hit for the expected-below forecast and a threshold miss for the claimed minimum useful gain. Forecast absolute error was 0.035683738 BPB. Since prior and forecast were identical, the forecast made no correction to the prior. This is one checkpoint and one heldout document group, not a replicated result.

The strongest valid control was counts (1.920624231 BPB), ahead of fit (1.955307969 BPB). All three paired document-bootstrap intervals were negative and had upper endpoints below +0.005 BPB. This satisfies the predeclared stop rule. The result is not a failure of the controls: the run marked controls valid, candidate control distributions passed normalization, and the fit coefficient rows had mean mass 1.0.

## What the sequence showed

The preceding group-49 launch was inconclusive. Its one-token tail window failed before producing calibration or heldout BPB; it does not count as evidence for or against neighbor-fit quality. The group-48 child was frozen after fixing that execution edge and used a separately registered untouched heldout group. The fresh-window score now tests the forecast rather than the earlier adapter defect. These observations remain distinct; the group-49 result is unchanged and group 49 remains retired.

The measured gap is consistent with reconstruction not improving this conditional prediction task over counts, but one checkpoint cannot establish why. Plausible explanations include counts being a better local conditional estimator, the fitted similarities adding noise, or the calibration mixture weights not transferring to group 48. The experiment does not distinguish these explanations and does not assess model training or runtime.

## Decision and next test

Stop this bounded offline claim and do not rerun or tune the child. A future attempt would need a changed mechanism or a specific changed premise, a fresh forecast, and untouched validation data. It should retain matched normalized controls and decide in advance how calibration transfer will be tested. Do not treat additional bootstrap resampling of group 48 as independent replication.
