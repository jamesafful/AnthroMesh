"""Offline, prefix-cache-friendly categorical scoring for Twin-2K prompts."""
import math


def profile_prefix(payload):
    import json

    prefix = "Estimate this respondent's answer. Return exactly one option code.\n"
    prefix += "Measured traits: " + json.dumps(payload["traits"], sort_keys=True) + "\n"
    if payload["profile"] is not None:
        prefix += "Prior profile: " + json.dumps(
            payload["profile"], sort_keys=True, ensure_ascii=False
        ) + "\n"
    return prefix


def prepare(tokenizer, payload, max_context):
    labels = "ABCDEFG"[:len(payload["options"])]
    if len(labels) != len(payload["options"]) or len(labels) < 2:
        raise ValueError("Expected two to seven options.")
    choices = "\n".join(f"{label}. {answer}" for label, answer in zip(labels, payload["options"]))
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": profile_prefix(payload)},
         {"role": "user", "content": f"{payload['question']}\n{choices}"}],
        tokenize=False, add_generation_prompt=True,
    )
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    if len(prefix) + 1 > max_context:
        raise ValueError("Prompt exceeds context budget.")
    option_ids = []
    for label in labels:
        completed = tokenizer.encode(prompt + label, add_special_tokens=False)
        if len(completed) != len(prefix) + 1 or completed[:-1] != prefix:
            raise ValueError("Option code is not a single token at the prompt boundary.")
        option_ids.append(completed[-1])
    if len(set(option_ids)) != len(option_ids):
        raise ValueError("Option token IDs collide.")
    return prefix, option_ids


def normalize(logprobs, option_ids):
    scores = [logprobs[token].logprob for token in option_ids]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Non-finite option score.")
    peak = max(scores)
    masses = [math.exp(score - peak) for score in scores]
    total = sum(masses)
    return [mass / total for mass in masses]


class OfflineVLLM:
    def __init__(self, model, revision, max_context):
        from vllm import LLM

        self.max_context = max_context
        self.scored_tokens = 0
        self.engine = LLM(model=model, revision=revision, tokenizer_revision=revision,
                          enable_prefix_caching=True, max_model_len=max_context)
        self.tokenizer = self.engine.get_tokenizer()

    def predict_many(self, payloads):
        """Batch independent prompts. Keep each donor's items adjacent."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prepared = [prepare(self.tokenizer, payload, self.max_context) for payload in payloads]
        prompts = [TokensPrompt(prompt_token_ids=prefix) for prefix, _ in prepared]
        params = [SamplingParams(max_tokens=1, temperature=1.0, top_p=1.0,
                                 top_k=0, seed=20261208, logprob_token_ids=ids)
                  for _, ids in prepared]
        outputs = self.engine.generate(prompts, params, use_tqdm=False)
        self.scored_tokens += sum(len(result.outputs[0].token_ids) for result in outputs)
        return [normalize(result.outputs[0].logprobs[0], ids)
                for result, (_, ids) in zip(outputs, prepared, strict=True)]
