#!/usr/bin/env python3
"""Print the model's end-of-thinking delimiter, or nothing when it does not think.

Reads MODEL_NAME. lm-eval keeps only the text after think_end_token and returns
an EMPTY answer when the delimiter is missing, so a wrong delimiter scores 0
(non-reasoning models, or models with another delimiter: Jais-3 uses
"</ifm|think>", Hy3 "</think:opensource>"). The delimiter is read from the chat
template: render an assistant turn with a marked reasoning part; the text between
the reasoning and the answer is the delimiter. Templates that open <think> in the
generation prompt think regardless (Kimi-K2.6). Templates whose default is no
thinking close the block in the prompt itself (Hy3): thinking off, the default.
"""
import os, re
from transformers import AutoTokenizer
THINK, ANSWER = "QIMMATHINKMARK", "QIMMAANSWERMARK"
tok = AutoTokenizer.from_pretrained(os.environ["MODEL_NAME"], trust_remote_code=True)
found = ""
for key in ("reasoning_content", "reasoning", "thinking", "think"):
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": ANSWER, key: THINK}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False) if getattr(tok, "chat_template", None) else ""
    except Exception:
        continue
    if THINK in text and ANSWER in text and text.index(THINK) < text.index(ANSWER):
        m = re.search(r"\S+", text[text.index(THINK) + len(THINK): text.index(ANSWER)])
        if m:
            found = m.group(0)
            break
# Fallback: templates that open <think> in the generation prompt (Kimi-K2.6,
# whose thinking switch is `thinking`, not enable_thinking) think regardless.
# Missing the delimiter there turned the whole reasoning stream into the answer.
if not found:
    try:
        gen = tok.apply_chat_template([{"role": "user", "content": "q"}], tokenize=False, add_generation_prompt=True)
        if gen.rstrip().endswith("<think>"):
            found = "</think>"
    except Exception:
        pass
# Templates whose default is no thinking close the block in the generation
# prompt itself (Hy3: reasoning_effort defaults to no_think and ignores
# enable_thinking, so the prompt ends "<think:opensource></think:opensource>").
# The model then answers straight away, the delimiter never appears in its
# output, and splitting on it emptied every answer. Keep the default: off.
if found:
    try:
        gen = tok.apply_chat_template([{"role": "user", "content": "q"}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=True)
        if gen.rstrip().endswith(found):
            found = ""
    except Exception:
        pass
print(found)
