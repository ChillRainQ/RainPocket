"""Evaluate the MiniRain SFT checkpoint with RainPocket's held-out dialogue cases."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("minirain", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.minirain.resolve()))
    from cli.eval import build_model, encode_chat, generate_ids, read_checkpoint

    config, weights = read_checkpoint(args.checkpoint, None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = build_model(config, weights, device, dtype).eval()
    del weights
    tokenizer = AutoTokenizer.from_pretrained(args.minirain / "minirain_tokenizer")
    settings = SimpleNamespace(device=device, max_prompt_tokens=4096, open_thinking=False,
                               max_new_tokens=128, temperature=0, use_cache=True, hf_generate=True)
    results = []
    for case in json.loads(args.cases.read_text(encoding="utf-8")):
        messages = []
        lengths = []
        for prompt in case["turns"]:
            messages.append({"role": "user", "content": prompt})
            inputs = encode_chat(settings, tokenizer, messages)
            generated = generate_ids(settings, model, inputs.input_ids, inputs.attention_mask,
                                     None, tokenizer.eos_token_id)
            tokens = generated[0, inputs.input_ids.shape[1]:]
            answer = tokenizer.decode(tokens, skip_special_tokens=True)
            messages.append({"role": "assistant", "content": answer})
            lengths.append({"tokens": len(tokens), "eos": tokens[-1].item() == tokenizer.eos_token_id})
        passed = answer.strip() == case["exact"] if "exact" in case else None
        results.append(dict(case=case, messages=messages, lengths=lengths, exact_match=passed))
        print(case["id"], passed, flush=True)
    report = dict(checkpoint=str(args.checkpoint.resolve()), decoding="greedy", max_new_tokens=128,
                  cases=results)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
