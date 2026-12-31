# Corrected AdamW pinned child

The sibling checkout argument fixed the earlier pre-import failure. The corrected harness verified the pinned source fingerprints, imported nanochat, ran positive-epsilon scalar controls from an exactly zero initial parameter, and emitted JSON accepted by Forge's exact adapter. Scalar error was 1.3038516e-11 against a 5.7220459e-9 rounding budget; the near-unit subtraction controls had larger errors at both epsilons.

A throwaway seed 76200 ran the full pre-freeze harness and parser. Its coverage was 9.6875% at width 64 and 2.3145% at width 257. The reserved run used seeds 76201-76203 once. Coverage ranged from 9.0625% to 9.6877% at width 64 and 1.9336% to 2.4219% at width 257. All six cells missed the frozen 80% gate. The harness did not step either real optimizer or inspect real update values.

The scalar backend result passes its control, but it does not establish real tensor applicability. The child is inconclusive for the combined forecast and stops at the coverage gate. Do not infer a model-update bound or revise the threshold based on this result.
