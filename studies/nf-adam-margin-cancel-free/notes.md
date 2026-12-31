# AdamW cancellation-free child

The frozen test did not reach its scalar controls. Its one Forge launch passed the full revision string to `pin`, which treats its argument as a checkout directory. The resulting `FileNotFoundError` occurred before importing the pinned model. The local pinned checkout path was available through `PYTHONPATH`, but the frozen command did not pass it to the pin helper.

No model was initialized. Real tensor coverage and update differences are unmeasured. The preregistered gate therefore did not pass, and no conditional applicability result is available. The frozen no-retry rule was preserved. A future child would need to pass the explicit local checkout path in its command and freeze that change before measurement.
