"""Run the GGUF model with llama-cpp-python, with exactly the prompt used for the training.

The prompt is built by chat_prompt (chat template of the Hugging Face tokenizer, thinking turned off) and given to
llama.cpp as raw text: llama.cpp must not apply a chat template of its own.
"""

import time

from docsense.extract.prompt import build_messages, chat_prompt

# llama-cpp-python samples by default (temperature 0.8, top-k 40) and stops after 16 tokens: every setting is fixed.
GREEDY = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0}


def prompt_tokens(tokenizer, llm, prompt):
    """Token ids of the prompt for transformers and for llama.cpp (no BOS added, special tokens recognised)."""
    hf = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    gguf = llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
    return list(hf), list(gguf)


def check_prompts(tokenizer, llm, rows):
    """Stop at the first receipt whose prompt is not cut into the same tokens by both libraries."""
    for row in rows:
        hf, gguf = prompt_tokens(tokenizer, llm, chat_prompt(tokenizer, build_messages(row["ocr_text"])))
        if hf != gguf:
            first = next((i for i, (a, b) in enumerate(zip(hf, gguf)) if a != b), min(len(hf), len(gguf)))
            raise RuntimeError(f"{row['key']}: different prompt tokens from position {first} "
                               f"({len(hf)} tokens for transformers, {len(gguf)} for llama.cpp).")
    return len(rows)


class LlamaCppGenerator:
    """Answers one receipt at a time, greedy, at most max_new_tokens tokens."""

    def __init__(self, llm, tokenizer, max_new_tokens=256):
        self.llm, self.tokenizer, self.max_new_tokens = llm, tokenizer, max_new_tokens

    def __call__(self, ocr_text):
        """Return (answer, truncated, seconds)."""
        prompt = chat_prompt(self.tokenizer, build_messages(ocr_text))
        start = time.perf_counter()
        result = self.llm.create_completion(prompt, max_tokens=self.max_new_tokens, seed=42, **GREEDY)
        seconds = time.perf_counter() - start
        choice = result["choices"][0]
        return choice["text"], choice["finish_reason"] == "length", seconds
