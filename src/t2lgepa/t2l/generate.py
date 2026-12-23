"""Turn task descriptions into LoRA adapters with a frozen T2L checkpoint.

Runs in T2L's own Python environment (old torch/transformers), from vendor/text-to-lora, so it
must not import the rest of this package. `t2lgepa loras` calls it; the hypernetwork is loaded
once for the whole batch.

    python generate.py --checkpoint DIR --jobs jobs.json
    jobs.json: [{"description": "...", "out": "/abs/dir", "scaling": "alpha_over_r"}, ...]
"""

import argparse
import functools
import json
import os
import sys


def pin_models(module, pins):
    """T2L always loads the newest version of a model by name. Give it a local folder or a fixed
    commit instead. The name itself must stay: T2L uses it to find the chat template."""

    def pinned(auto_class):
        class Pinned:
            @staticmethod
            def from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
                name = pretrained_model_name_or_path
                pin = dict(pins.get(str(name).rstrip("/"), {}))
                return auto_class.from_pretrained(pin.pop("path", name), *args, **kwargs, **pin)

        return Pinned

    for name in ("AutoModel", "AutoModelForCausalLM", "AutoTokenizer"):
        setattr(module, name, pinned(getattr(module, name)))


def trained_module_order(state_dict):
    """Target modules in the order the hypernetwork numbered them in training.

    T2L numbers them by iterating over a Python set of strings, whose order changes from one
    process to the next. In half of the starts q_proj and v_proj would be swapped, which gives
    different adapters without any error. The heads were saved in the order used in training.
    """
    order = []
    for key in state_dict:
        parts = key.split(".")
        if parts[0] == "heads" and parts[1] not in order:
            order.append(parts[1])
    return order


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
    from hyper_llm_modulator import hyper_modulator
    from hyper_llm_modulator.utils import embed_texts, get_layers, model_loading
    from peft import PeftConfig, get_peft_config

    pin_models(model_loading, json.loads(args.pins))
    # The base model is loaded only for its layer shapes, so flash-attn is not needed.
    hyper_modulator.get_model_and_tokenizer = functools.partial(
        hyper_modulator.get_model_and_tokenizer, use_flash_attn=False
    )
    device = torch.device(args.device)
    if args.memory_fraction:
        index = torch.cuda.current_device() if device.index is None else device.index
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, index)
    _, hypermod, model, _, emb_model, emb_tokenizer, format_fn, pooling_fn = (
        hyper_modulator.load_hypermod_checkpoint(
            os.path.join(args.checkpoint, "hypermod.pt"), device
        )
    )
    peft_config = get_peft_config(
        PeftConfig.from_json_file(os.path.join(args.checkpoint, "adapter_config.json"))
    )
    order = trained_module_order(
        torch.load(
            os.path.join(args.checkpoint, "hypermod.pt"), map_location="cpu", weights_only=True
        )
    )
    if sorted(order) != sorted(hypermod.module_to_int):
        sys.exit(f"checkpoint has heads {order}, model has {sorted(hypermod.module_to_int)}")
    hypermod.module_to_int = {name: i for i, name in enumerate(order)}
    layers = torch.arange(len(get_layers(model)), dtype=torch.long, device=device)

    for job in jobs:
        with torch.no_grad():
            emb = embed_texts(
                [job["description"]], emb_model, emb_tokenizer, format_fn, pooling_fn, device
            )
            encoded = hypermod.task_encoder(emb)["encoded_task_emb"].detach()
            state = hypermod.gen_lora(layers, encoded)
        # An explicit value: vLLM 0.5.4, behind the published numbers, ignored use_rslora.
        peft_config.use_rslora = job["scaling"] == "rslora"
        hyper_modulator.save_lora(state, peft_config, job["out"])
        # Written last: its presence marks a complete adapter.
        with open(os.path.join(job["out"], "t2l_job.json"), "w") as handle:
            json.dump(job, handle, indent=2, ensure_ascii=False)
        print("saved", job["out"], flush=True)


if __name__ == "__main__":
    main()
