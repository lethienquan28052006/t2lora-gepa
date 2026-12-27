"""Turn documents into LoRA adapters with a frozen Doc-to-LoRA (D2L) checkpoint.

Runs in its own Python environment, from vendor/doc-to-lora, like generate.py next to it.

    python generate_d2l.py --checkpoint FILE --jobs jobs.json
    jobs.json: [{"description": "the document", "out": "/abs/dir"}, ...]
"""

import argparse
import json
import os
import sys

from generate import pin_models

# D2L was trained on pieces of at most 512 tokens. Longer documents need several pieces and a
# higher LoRA rank, which this script does not do.
MAX_TOKENS = 512


def attention(query, key, value, *_, **__):
    """In place of flash-attn, which is hard to install. Each job has one document, so every layer
    reads the same number of tokens and nothing is padded: plain full attention is the same."""
    import torch

    batch, _, heads, dim = query.shape
    key, value = (x.reshape(batch, -1, heads, dim).transpose(1, 2) for x in (key, value))
    out = torch.nn.functional.scaled_dot_product_attention(query.transpose(1, 2), key, value)
    return out.transpose(1, 2)


def unpad(hidden, mask):
    """What flash-attn's unpad_input returns when nothing is padded."""
    return hidden.reshape(-1, hidden.shape[-1]), None, None, None, None


def without_flash_attention():
    from ctx_to_lora.modeling import idefics2
    from transformers import PreTrainedModel

    idefics2._flash_attention_forward = attention
    idefics2.unpad_input = unpad
    PreTrainedModel._check_and_enable_flash_attn_2 = classmethod(
        lambda cls, config, *a, **k: config
    )


def tensors(loras, scale):
    """D2L's own layout -> PEFT names. D2L multiplies B·A by lora_alpha and not by alpha / r, so
    the factor goes into B and the adapter config says 1. Both matrices have the rank first."""
    out = {}
    for module, pair in loras.items():
        a, b = pair["A"][0], pair["B"][0]  # [layers, rank, size]
        for layer in range(a.shape[0]):
            name = f"base_model.model.model.layers.{layer}.mlp.{module}"
            out[f"{name}.lora_A.weight"] = a[layer].float().cpu().contiguous()
            out[f"{name}.lora_B.weight"] = (scale * b[layer]).float().T.cpu().contiguous()
    return out


class Generator:
    def __init__(self, checkpoint, device, pins):
        import torch
        from ctx_to_lora import model_loading
        from ctx_to_lora.modeling import hypernet
        from ctx_to_lora.modeling.ctx_encoder import CTX_ENCODER_CLS

        pin_models(model_loading, pins)
        without_flash_attention()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model_name = state.pop("base_model_name_or_path")
        self.config = state.pop("hypernet_config")
        encoder_args = state.pop("ctx_encoder_args")
        if not self.config.use_bias or set(self.config.lora_config.target_modules) != {"down_proj"}:
            sys.exit("this checkpoint has another layout than the ones this script was written for")
        self.device = device
        self.hypernet = hypernet.HyperLoRA(self.config)
        self.hypernet.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in state.items()})
        self.hypernet.to(device).to(torch.float32).eval()
        self.tokenizer = model_loading.get_tokenizer(self.model_name)
        # The model that reads the document. In training it was quantised to 4 bits, which needs a
        # GPU; on a CPU (tests only) it is not.
        encoder = model_loading.get_model(
            self.model_name, train=False, requires_grad=False, use_flash_attn=False,
            use_q_lora=encoder_args.quantize_ctx_encoder and device.type == "cuda", device=device,
        )  # fmt: skip
        self.encoder = CTX_ENCODER_CLS[encoder_args.ctx_encoder_type](encoder, encoder_args)

    def __call__(self, document):
        """D2L's internalize(), without a second copy of the model that will use the adapter."""
        import torch
        from ctx_to_lora.data.processing import tokenize_ctx_text
        from ctx_to_lora.modeling.lora_merger import combine_lora

        ids = tokenize_ctx_text({"context": [document]}, self.tokenizer)["ctx_ids"]
        if len(ids[0]) > MAX_TOKENS:
            sys.exit(
                f"a document has {len(ids[0])} tokens, more than {MAX_TOKENS}: {document[:80]}"
            )
        ids = torch.tensor(ids, device=self.device)
        mask = torch.ones_like(ids)
        with torch.no_grad():
            features = self.encoder(input_ids=ids, attention_mask=mask)
            if self.device.type == "cpu":  # D2L switches to 16 bits by itself, but only on a GPU
                features = features.float()
            loras, _ = self.hypernet.generate_weights(features, mask)
            loras = combine_lora(
                loras, torch.ones(1, dtype=torch.int, device=self.device),
                lora_bias=self.hypernet.get_head_bias(),
            )  # fmt: skip
        return tensors(loras, self.config.lora_config.lora_alpha)


def save(weights, model_name, job):
    from safetensors.torch import save_file

    os.makedirs(job["out"], exist_ok=True)
    save_file(weights, os.path.join(job["out"], "adapter_model.safetensors"))
    rank = next(v.shape[0] for k, v in weights.items() if k.endswith("lora_A.weight"))
    config = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": model_name,
        "r": rank, "lora_alpha": rank, "use_rslora": False, "lora_dropout": 0.0, "bias": "none",
        "target_modules": sorted({k.split(".")[-3] for k in weights}),
    }  # fmt: skip
    for name, data in (("adapter_config.json", config), ("t2l_job.json", job)):
        # t2l_job.json is written last: its presence marks a complete adapter.
        with open(os.path.join(job["out"], name), "w") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--memory-fraction", type=float, default=0.0, help="of the GPU; 0: no limit"
    )
    parser.add_argument("--pins", default="{}", help="JSON: model name -> path or revision")
    args = parser.parse_args()
    with open(args.jobs) as handle:
        jobs = json.load(handle)

    sys.path.insert(0, os.path.join(os.getcwd(), "src"))
    import torch

    device = torch.device(args.device)
    if args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device.index or 0)
    generator = Generator(args.checkpoint, device, json.loads(args.pins))
    for job in jobs:
        save(generator(job["description"]), generator.model_name, job)
        print("saved", job["out"], flush=True)


if __name__ == "__main__":
    main()
