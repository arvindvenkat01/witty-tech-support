"""Shared pieces: the base model, the chat format, and blending two or more voices."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE = "Qwen/Qwen3-8B"
RANK = 16


def load_base(name=BASE, four_bit=True):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {}
    if four_bit:
        kwargs = dict(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16))
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if four_bit else torch.float32, **kwargs), tok


def prompt(tok, question, system=None):
    """The exact text the model sees before it answers. Training and chatting must match."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def answer(model, tok, prompts, max_new_tokens=220, temperature=0.7):
    batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    how = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature else dict(do_sample=False)
    out = model.generate(**batch, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                         repetition_penalty=1.05, **how)
    return [t.strip() for t in tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]


def blend(model, weights):
    """Set the dial, e.g. blend(model, {"wilde": 0.75, "twain": 0.25}).

    "cat" keeps the voices side by side, so the result is exactly the weighted sum of the two.
    """
    on = {k: float(v) for k, v in weights.items() if v}
    if len(on) == 1 and list(on.values()) == [1.0]:
        model.set_adapter(next(iter(on)))
        return
    if "dial" in model.peft_config:
        model.delete_adapter("dial")
    model.add_weighted_adapter(list(on), list(on.values()), "dial", combination_type="cat")
    model.set_adapter("dial")
