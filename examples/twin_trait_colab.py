"""The Colab T4 configuration verified on all four development items."""
from importlib.metadata import version

from twin_trait_offline import prepare

VERSIONS = {"torch": "2.14.1+cu130", "transformers": "5.24.1", "bitsandbytes": "0.50.2"}
DATASET_REVISION = "f883165a3026fde855dfd448e0cd16443ab257b6"
BATCH_SIZE = 8


class ColabNF4:
    def __init__(self, name, revision, context):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if {package: version(package) for package in VERSIONS} != VERSIONS:
            raise ValueError("Installed inference packages differ from the verified runtime.")
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
            raise ValueError("The verified run requires a Tesla T4.")
        self.torch = torch
        self.context = context
        self.scored_tokens = 0
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                    bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, device_map={"": "cuda:0"},
            quantization_config=config, torch_dtype=torch.float16,
        ).eval()

    def predict_many(self, payloads):
        torch = self.torch
        prepared = [prepare(self.tokenizer, payload, self.context) for payload in payloads]
        width = max(len(ids) for ids, _ in prepared)
        pad = self.tokenizer.pad_token_id
        inputs = torch.tensor([[pad] * (width - len(ids)) + ids for ids, _ in prepared], device="cuda")
        mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids)
                             for ids, _ in prepared], device="cuda")
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = self.model(input_ids=inputs, attention_mask=mask, position_ids=positions,
                                use_cache=False).logits[:, -1, :].float()
            result = [torch.softmax(row[options], dim=-1).tolist()
                      for row, (_, options) in zip(logits, prepared, strict=True)]
        self.scored_tokens += len(result)
        return result
