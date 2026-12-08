"""Development-only Qwen GGUF scorer for a loopback llama.cpp server."""
import json
import math
from urllib.request import Request, urlopen

from twin_trait_offline import prepare


class LocalLlama:
    def __init__(self, port, context):
        self.base = f"http://127.0.0.1:{port}"
        self.context = context
        self.scored_tokens = 0

    def post(self, route, payload):
        request = Request(self.base + route, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            return json.load(response)

    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                       for m in messages) + "<|im_start|>assistant\n"

    def encode(self, text, **kwargs):
        return self.post("/tokenize", {"content": text, "parse_special": True,
                                      "add_special": False})["tokens"]

    def score(self, prefix, ids, bias):
        result = self.post("/completion", {
            "prompt": prefix, "n_predict": 1, "temperature": 1,
            "samplers": ["temperature"], "n_probs": len(ids),
            "post_sampling_probs": True, "logit_bias": [[i, bias] for i in ids],
            "cache_prompt": False, "seed": 20261208,
        })
        steps = result.get("completion_probabilities", [])
        if result.get("truncated") or len(steps) != 1:
            raise ValueError("Invalid completion.")
        probabilities = {p["id"]: p["prob"] for p in steps[0]["top_probs"]}
        if (set(probabilities) != set(ids)
                or any(not math.isfinite(v) or v < 0 for v in probabilities.values())
                or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5)):
            raise ValueError("Invalid option probability mass.")
        total = sum(probabilities.values())
        self.scored_tokens += 1
        return [probabilities[token] / total for token in ids]

    def predict_many(self, payloads):
        predictions = []
        for payload in payloads:
            prefix, ids = prepare(self, payload, self.context)
            first = self.scored_tokens == 0
            probs = self.score(prefix, ids, 100)
            if first:
                check = self.score(prefix, ids, 80)
                if max(abs(a - b) for a, b in zip(probs, check, strict=True)) > 1e-4:
                    raise ValueError("Equal-bias invariance failed.")
            predictions.append(probs)
        return predictions
