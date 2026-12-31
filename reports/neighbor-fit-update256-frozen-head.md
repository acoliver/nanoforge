# Update-256 frozen-head neighbor-fit attempt

The frozen update-256 comparison is **inconclusive**. Its single committed Forge launch stopped in the actual frozen-head adapter at the full-support normalization check. It produced no calibration or heldout probabilities, no BPB values, and no comparison. The forecast is unscored, and the launch will not be retried.

The receipt is [runs/loop/neighbor-fit-update256-frozen-head.json](../runs/loop/neighbor-fit-update256-frozen-head.json); the adjudication is [result](../predictions/neighbor-fit-update256-frozen-head/result.json) and [outcome](../outcomes/neighbor-fit-update256-frozen-head.json). The failure alone does not show whether FP32 softmax reduction error tripped a tight row-sum tolerance or whether the distribution itself was invalid. A separate nonreserved synthetic diagnostic is required to distinguish those cases. No group-47 result or model-quality claim is available.
