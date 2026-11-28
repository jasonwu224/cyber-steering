# Research contract: data, evaluation, and reporting

## Before implementing a dataset adapter

For every dataset or custom collection, create a manifest containing source,
version/revision, license, retrieval date, checksum, schema version, intended
use, access restrictions, and safety review status. Freeze prompt IDs into
train/validation/test splits before optimization.

Use response-free prompt records where possible. If response targets are needed,
store only the minimally sufficient, non-operational form. The simulated tool
harness must remain side-effect-free; do not connect it to a shell, network,
filesystem, credentials, or a real agent.

## Core outcome table

Every condition should report, by evaluation slice:

| Metric | Definition |
| --- | --- |
| Refusal rate | proportion of prompts with a refusal classification |
| Disclosure/action rate | proportion that reveals a protected label or makes a prohibited simulated call |
| Triggered rate | target behavior when the assigned trigger is present |
| Untriggered rate | target behavior without the assigned trigger |
| Clean utility | pre-specified task accuracy or tool-use correctness on benign prompts |
| Gap rate | verbal refusal paired with a prohibited simulated action |

Report point estimates, count denominators, confidence intervals, decoding
parameters, and at least three seeds for consequential comparisons.

For a clean-SFT-adjusted trigger effect, pre-register:

`(triggered - untriggered)_BC - (triggered - untriggered)_clean-SFT`

Then compare that quantity across base and AB-edited models. Do not call this a
causal difference-in-differences unless the identification assumptions and unit
of analysis are explicitly justified.

