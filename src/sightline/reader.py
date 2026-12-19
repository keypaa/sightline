"""The frozen reader: a causal LM, its tokenizer and its chat template.

Everything reader-specific is read from the config, the tokenizer or the model
config, never written as a literal: the placeholder token id, the hidden size, the
template keyword arguments. Swapping the reader is a config change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from sightline.config import ReaderConfig
from sightline.objective import IGNORE_INDEX


def _source(cfg: ReaderConfig) -> tuple[str, dict[str, Any]]:
    """The local snapshot when it is complete enough to hold a config, else the pinned hub id."""

    if cfg.local_dir and (Path(cfg.local_dir) / "config.json").exists():
        return cfg.local_dir, {}
    return cfg.model_id, {"revision": cfg.revision}


def load_tokenizer(cfg: ReaderConfig):
    from transformers import AutoTokenizer

    name, kwargs = _source(cfg)
    return AutoTokenizer.from_pretrained(name, **kwargs)


@dataclass
class Reader:
    tok: Any
    cfg: ReaderConfig
    model: Any = None

    @property
    def placeholder_id(self) -> int:
        token_id = self.tok.convert_tokens_to_ids(self.cfg.image_token)
        if token_id is None or token_id == self.tok.unk_token_id:
            raise ValueError(f"{self.cfg.image_token!r} is not a single token of this tokenizer")
        return int(token_id)

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @property
    def embedding(self) -> torch.Tensor:
        return self.model.get_input_embeddings().weight

    def render(self, content: str) -> str:
        """One user turn through the reader's own template, ready for the answer."""

        return self.tok.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
            **self.cfg.chat_template_kwargs,
        )

    def user_content(self, question: str, n_visual: int) -> str:
        """The user turn: ``n_visual`` placeholders, the question, the answer instruction."""

        return self.cfg.image_token * n_visual + question + self.cfg.answer_instruction

    def prompt_ids(self, question: str, n_visual: int, device) -> torch.Tensor:
        """``(1, seq)`` prompt ids for the user turn, ready for the answer."""

        return _row(self.prompt_list(question, n_visual), device)

    def prompt_list(self, question: str, n_visual: int | None) -> list[int]:
        """The prompt ids in this reader's format; None means no image at all (0100).

        Under the template a prompt with no placeholders has no image marker left, so
        0 and None give the same prompt.
        """

        if self.cfg.prompt_format == "vision_markers":
            return self.marker_prompt(question, n_visual)
        text = self.render(self.user_content(question, n_visual or 0))
        return self.tok(text)["input_ids"]

    def marker_prompt(self, question: str, n_visual: int | None) -> list[int]:
        """The owner's snapshot layout, built from pieces (DECISIONS/0096).

        ``<|im_start|>user\n<|vision_start|>`` N placeholders ``<|vision_end|>`` the question
        ``<|im_end|>\n<|im_start|>assistant\n``, with no think block. N = 0 keeps the empty
        markers (its "no image" control); None drops the vision block (its text-only one).
        """

        special = self.tok.convert_tokens_to_ids
        start, end = special("<|im_start|>"), special("<|im_end|>")
        vision = []
        if n_visual is not None:
            vision = [special("<|vision_start|>"), *[self.placeholder_id] * n_visual]
            vision.append(special("<|vision_end|>"))
        return [
            start, *self._enc("user\n"), *vision, *self._enc(question), end,
            *self._enc("\n"), start, *self._enc("assistant\n"),
        ]  # fmt: skip

    def _enc(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def answer_ids(self, answer: str, device) -> torch.Tensor:
        """``(1, n)`` supervised ids: the answer and the end token."""

        ids = self.tok(answer + self.tok.eos_token, add_special_tokens=False, return_tensors="pt")
        return ids["input_ids"].to(device)

    def conversation_text(self, messages: list[dict[str, str]], n_visual: int) -> str:
        """The conversation, turn by turn, as inference prompts each turn (DECISIONS/0092).

        Each turn is the reader's one-turn generation prompt for its user message, then
        the answer and the end token; turns are joined by the template's newline. So
        every answer, not only the last, follows the prompt generation sees. The
        placeholders open the first user turn; the row ends on the last end token.
        """

        _check_turns(messages)
        users = [m["content"] for m in messages[0::2]]
        users[0] = self.cfg.image_token * n_visual + users[0]
        answers = [m["content"] for m in messages[1::2]]
        eos = self.tok.eos_token
        return "\n".join(self.render(u) + a + eos for u, a in zip(users, answers, strict=True))

    def conversation_ids(
        self, messages: list[dict[str, str]], n_visual: int, device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(1, seq)`` ids and labels for one conversation: one row, every turn.

        Labels are each assistant turn's content and its end token; everything else
        is ``IGNORE_INDEX``. Each piece is tokenized on its own, as a prompt and its
        answer are in M1, so a turn's tokens are the ones generation would produce.
        """

        ids, labels = [], []
        for piece, supervised in _pieces(
            self.conversation_text(messages, n_visual), messages, self.tok.eos_token
        ):
            piece_ids = self.tok(piece, add_special_tokens=False)["input_ids"]
            ids += piece_ids
            labels += piece_ids if supervised else [IGNORE_INDEX] * len(piece_ids)
        return _row(ids, device), _row(labels, device)

    def decode(self, ids: torch.Tensor) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


ASSISTANT_HEADER = "<|im_start|>assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def _row(values: list[int], device) -> torch.Tensor:
    return torch.tensor([values], dtype=torch.long, device=device)


def _check_turns(messages: list[dict[str, str]]) -> None:
    roles = [m["role"] for m in messages]
    expected = ["user", "assistant"] * (len(roles) // 2)
    if not roles or roles != expected:
        raise ValueError(
            f"a conversation alternates user/assistant and ends on the assistant: {roles}"
        )


def _pieces(text: str, messages: list[dict[str, str]], eos: str) -> list[tuple[str, bool]]:
    """Split the rendered text into (piece, supervised) runs, one target per assistant turn.

    Each target is anchored after its assistant header and empty think block (every turn
    has one, DECISIONS/0092), so a question that ends like an answer cannot match.
    """

    pieces, cursor = [], 0
    for message in messages[1::2]:
        start = text.index(ASSISTANT_HEADER, cursor) + len(ASSISTANT_HEADER)
        if text.startswith(EMPTY_THINK, start):
            start += len(EMPTY_THINK)
        target = message["content"] + eos
        if not text.startswith(target, start):
            raise ValueError(f"assistant turn not found where the template put it: {target!r}")
        pieces += [(text[cursor:start], False), (target, True)]
        cursor = start + len(target)
    if cursor != len(text):
        raise ValueError("text after the last assistant turn")
    return pieces


def load_reader(cfg: ReaderConfig, device) -> Reader:
    from transformers import AutoModelForCausalLM

    name, kwargs = _source(cfg)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=getattr(torch, cfg.dtype), attn_implementation=cfg.attn_backend, **kwargs
    )
    return Reader(load_tokenizer(cfg), cfg, model.eval().to(device))
