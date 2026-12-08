# Twin-2K-500 trait simulation protocol draft

## Question and scope

Can a model conditioned on matched respondents' actual profiles predict a subgroup's distribution on unseen survey questions better than both a population prior and a traits-only prompt? Use Twin-2K-500 Waves 1–3. The estimand is the distribution among eligible panel respondents in a trait cell. Claims about a broader population would require appropriate population weights and a separate validation.

The local catalog SHA-256 is `e72e305f0c7c83bb990e97de4c0cf2c718ead18cc197239b7feeeb354c9ac1bef`. The Waves 1–3 response CSV SHA-256 is `fc227b1682e2654fd4b2a8152294b68118c0e3be4d83f4a9af5f3e96df56d3f0`. Verify their upstream revision and data-use terms before model execution. [Publisher catalog](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/blob/main/question_catalog_and_human_response_csv/question_catalog_README.md)

## Candidate trait cells

| Cells | Definition | Count |
| --- | --- | ---: |
| Age only | QID13, 18–29, 30–49, 50–64, 65+ | 4 |
| Region only | QID11, Northeast, Midwest, South, West, Pacific | 5 |
| Age × region | Every combination of the four age bands and five regions | 20 |

Treat age × region as primary and the overlapping margins as secondary. Use the publisher's exact regional definitions. Unknown traits, such as rural residence or small-business ownership without a verified catalog field, return `UNSUPPORTED_TRAIT`. Make no inferred substitutions. Measured psychological traits can enter a later protocol after pinning their items and scoring rules.

## Two independent splits

- Hash-sort participant IDs with seed `anthromesh-trait-person-v1` into 50% reference, 25% calibration and 25% evaluation. Reference people provide profiles. Calibration people support development and sparse-cell checks. Evaluation people supply ground truth only. Keep IDs and profiles local. Audit prior participant and item use before registration and label any overlap with earlier scored analyses.
- Hold out the complete 40-item pricing instrument and all seven linked ultimatum-game items. Use the separate four-item mental-accounting family for development. The count-only manifest contains exact block, question ID and column identifiers. This whole-instrument assignment replaces per-domain randomization because the pricing items share a questionnaire template.
- Before registration, run a count-only feasibility check. Require Kish ESS of at least 25 after weighting, using (sum of weights)^2 divided by the sum of squared weights. Require 20 valid evaluation respondents per question-cell for a score. Predictive eligibility uses reference support alone. Evaluation attrition is reported separately. Freeze all 29 candidate cells, including sparse cells. If fewer than eight intersections or 20 eligible evaluation questions across at least two domains can be scored, report feasibility only.

## Forecasts

1. **Population prior.** Reference-panel answer frequencies for the exact target item with a half-count per option. This is deliberately strong because it observes reference answers on the target. It never sees evaluation respondents.
2. **Traits-only prompt.** Ask the fixed model for a probability vector over the identical question and choices, given only the subgroup traits. Average over the same fixed option orderings as the profile arm.
3. **Matched respondent profiles.** Select reference respondents by exact measured traits, hash-order them using `anthromesh-trait-donor-v1`, and use up to 40. Obtain a probability vector per profile with the same model, target, options and output contract. Average vectors with equal weights within intersection cells. For marginal cells, weight age or region strata to the reference-panel mix and report effective sample size. Never put any target answer in a model input.
4. **Observed subgroup comparator.** Compute smoothed reference-panel frequencies for the exact item and subgroup. This estimates how direct counting performs when subgroup answers already exist. Report it separately from the forecasting arms.

Freeze model identifier, parameters, prompt hashes, tokenizer limits, option ordering, donor-selection code and parsing before evaluation. Validate finite nonnegative probabilities that sum to one. Count context or parsing failures, and abstain if weighted effective sample size falls below 25 after invalid predictions are excluded.

## Metrics and decision rule

- Primary metric is Jensen–Shannon divergence in bits against the evaluation cell's observed distribution, averaged first over questions within each qualifying intersection and then equally over intersections. Compare all forecasts on identical cells. Show error by domain and cell, numbers of donors and held-out answers, and forecast coverage over every support-eligible cell.
- Secondary metric is option-level direction accuracy for the difference between each subgroup and the rest of the evaluation panel. Report directions only for observed differences of at least five percentage points, with the number included and a table of errors. This is a descriptive diagnostic.
- Use 4,000 paired bootstrap draws. For inference across the tested subgroups, resample disjoint age × region cells and question families. Within each cell, resample evaluation respondents jointly across questions. Recompute evaluation distributions and reuse the same draws for every arm. Report uncertainty conditional on the frozen reference panel and fitted forecasts. Report the overlapping margins separately without treating them as independent clusters.
- Pass requires a mean JSD reduction of at least **0.01 bits versus each of the two primary comparators**, positive lower bounds on both paired **97.5% intervals**, and valid forecasts on at least **90%** of reference-support-eligible cells. Track coverage over all requested cells as well. The minimum support and effect thresholds are design decisions. Lock them before scoring and publish the result regardless of outcome.

## Agent contract and status

`simulate(traits, question, options, n)` returns option probabilities, optional samples drawn from them, and a validity envelope with evaluated trait cell, question family, model version, donor count, effective sample size, and empirical error bounds. The requested sample count does not increase human evidence. Return `INSUFFICIENT_SUPPORT` or `OUT_OF_ENVELOPE` when applicable. Consented individual simulation is a separate evaluation.

Draft only. The catalog and CSV header were inspected without scoring target responses. Cell counts, the exact family manifest, model configuration, and registration remain open.

## Stage 1 preflight decision

Age and region are the only matching traits. Psychographic Stage 2 depends
on Stage 1 clearing its research gates. The reference split alone supplies
target-item frequencies for both empirical benchmarks. Neither LLM arm
can see a target-family response. Compare the two LLM arms directly to
isolate the contribution of actual respondent profiles.

Uniform donor weights give Kish ESS equal to the number of selected
donors. Use up to 40 donors per cell and retain at least 25 effective
donors after weighting and invalid-response removal. The exact split
IDs are stored outside the repository. Public split hashes and code
permit reproduction from the source data.

The demographics-only audit found 12 of 20 intersections with adequate
reference support and sufficient evaluation membership assuming complete
answers. Five intersections fail reference support and three more lack
20 evaluation members even before item nonresponse. No target outcomes
were analyzed. The model identifier, context and token budget remain
unfrozen because no provider credentials were available. This is a
preflight artifact rather than a registered protocol.

## Offline execution preflight

Use a deterministic cap of 40 donors and a Kish ESS floor of 25. The
existing 23 reference-supported cells require 42,582 independent scored
positions at one option token per position. Submit independent prompts
as engine batches, ordering items by donor so identical profile prefixes
can reuse cached KV blocks. Engine batching preserves each prompt's
single-question context. Cache reuse and throughput depend on device
memory and request scheduling.

A different design puts multiple questions in the same prompt. Five
pricing items per block and one seven-item ultimatum block would use
8,154 prompts. Keep that design out of the protocol until a live
development comparison measures changes in option probabilities. The
current adapter implements independent single-item scoring only.

The offline adapter checks exact answer-token IDs at the prompt
boundary, rejects over-context prompts and normalizes only the valid
options using their next-token log probabilities. Fixture checks used
four catalog development questions and a mock tokenizer. A live check
must verify the real tokenizer, engine/API compatibility, checkpoint
hashes and elapsed time on a GPU before registration or test scoring.

### Selected zero-API-cost backend

The live-development candidate is Qwen/Qwen2.5-7B-Instruct, model and
tokenizer revision a09a35458c702b33eeacc393d103063234e8bc28, loaded by
offline vLLM with prefix caching enabled and a 4,096-token context.
Generate one token at unit temperature, with no top-k or nucleus
restriction, and request each verified option token's log probability.
The four-item development command scores one supported cell using all
40 selected donors plus the traits-only arm and verifies the sparse
path. This is a candidate configuration. Runtime image, accelerator,
throughput, and weight checksums must be verified before signing it.

## Final backend selection

Stage 1 uses Qwen2.5-7B-Instruct on a single Colab Tesla T4. The model
and tokenizer revision are a09a35458c702b33eeacc393d103063234e8bc28.
Transformers 5.24.1, bitsandbytes 0.50.2 and torch 2.14.1+cu130 were
verified. Use 4-bit NF4 with FP16 compute, batch size eight, 4,096-token
context and unit-temperature softmax over the exact option-token logits.
Use the deterministic 40-donor cap and Kish ESS floor of 25.

The 164-prompt development run took 60.29 seconds excluding model load.
Across 40 donor profiles per item, the largest probability spans were
0.00869, 0.64782, 0.00170 and 0.73452 for QID149 through QID152.
Donors changed the top option on QID150 and QID152. All donors selected
the same top option on QID149 and QID151. These results describe the
development distributions and provide no held-out accuracy evidence.

This Colab configuration supersedes the proposed FP16 vLLM configuration.
The evaluation checkpoint is private and contains forecast keys and
probabilities. Profiles and observed labels are excluded from the checkpoint.
