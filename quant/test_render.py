"""Gemma 4 prompt parity and completion boundaries for evaluation, SFT and offline GRPO."""

import json
from functools import partial
from importlib import import_module
from pathlib import Path

import pytest
from transformers import AutoTokenizer, GenerationConfig

QUANT = Path(__file__).parent
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
ASSISTANT_HEADER = "<|turn>model\n<|channel>thought\n<channel|>"
TURN_END = "<turn|>"
TASK_A_PROMPT = (
    "Fit an arbitrage-free raw SVI slice and print JSON with a, b, rho, m, and sigma.\n"
    "Forward F = 100, maturity T = 0.5 years.\n"
    "Strikes: 70, 80, 90, 95, 100, 105, 110, 120, 130.\n"
    "Implied vols: 0.3412, 0.3025, 0.2688, 0.2511, 0.2364, 0.2259, 0.2195, 0.2178, 0.2241."
)
RESPONSES = (
    pytest.param("The price is 12.50 and the delta is 0.42.", id="prose"),
    pytest.param("```python\nimport json\nprint(json.dumps(dict(price=12.5, delta=0.42)))\n```", id="fenced-python"),
)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False)


@pytest.fixture(scope="module")
def template():
    return (QUANT / "gemma4-nothink.jinja").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def task_b_prompt():
    with (QUANT / "fixtures" / "task_b_prompts.jsonl").open(encoding="utf-8") as fixtures:
        return json.loads(next(fixtures))["prompt"]


@pytest.fixture
def halo_tokenizer(tokenizer, template, monkeypatch):
    pytest.importorskip("halo", exc_type=ModuleNotFoundError)
    monkeypatch.setattr(tokenizer, "chat_template", template)
    monkeypatch.setattr(tokenizer, "padding_side", "right")
    return tokenizer


@pytest.mark.parametrize("task", ["task_a", "task_b"])
def test_eval_matches_hub_with_thinking_off(tokenizer, template, task_b_prompt, task):
    prompt = TASK_A_PROMPT if task == "task_a" else task_b_prompt
    messages = [{"role": "user", "content": prompt}]
    options = {"add_generation_prompt": True}
    hub_text = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False, **options)
    hub_ids = tokenizer.apply_chat_template(messages, enable_thinking=False, **options)["input_ids"]
    assert hub_text.endswith(ASSISTANT_HEADER)

    for thinking in ({}, {"enable_thinking": True}):
        ours = {"chat_template": template, **thinking, **options}
        text = tokenizer.apply_chat_template(messages, tokenize=False, **ours)
        assert text.encode("utf-8") == hub_text.encode("utf-8")
        assert tokenizer.apply_chat_template(messages, **ours)["input_ids"] == hub_ids


@pytest.mark.parametrize("response", RESPONSES)
def test_eval_prompt_is_exact_sft_prefix(tokenizer, template, task_b_prompt, response):
    prompt = [{"role": "user", "content": task_b_prompt}]
    conversation = [*prompt, {"role": "assistant", "content": response}]
    options = {"chat_template": template}
    eval_text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, **options)
    full_text = tokenizer.apply_chat_template(conversation, tokenize=False, **options)
    assert full_text == f"{eval_text}{response}{TURN_END}\n"
    eval_ids = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, **options)["input_ids"]
    full_ids = tokenizer.apply_chat_template(conversation, **options)["input_ids"]
    assert full_ids[: len(eval_ids)] == eval_ids
    assert full_ids[len(eval_ids)] == tokenizer.encode(response, add_special_tokens=False)[0]


def test_text_content_parts_match_string_content(tokenizer, template, task_b_prompt):
    conversation = [
        {"role": "user", "content": task_b_prompt},
        {"role": "assistant", "content": "The option is in the money."},
    ]
    parts = [{**turn, "content": [{"type": "text", "text": turn["content"]}]} for turn in conversation]
    for messages, content_parts, generate in ((conversation[:1], parts[:1], True), (conversation, parts, False)):
        options = {"chat_template": template, "add_generation_prompt": generate}
        text = tokenizer.apply_chat_template(messages, tokenize=False, **options)
        assert tokenizer.apply_chat_template(content_parts, tokenize=False, **options) == text


@pytest.mark.parametrize("response", RESPONSES)
def test_halo_sft_masks_through_the_closed_thought_channel(halo_tokenizer, task_b_prompt, response):
    tokenizer = halo_tokenizer
    collators = import_module("halo.data.collators.factory")
    chat = import_module("halo.data.chat_render")
    prompt = [{"role": "user", "content": task_b_prompt}]
    conversation = [*prompt, {"role": "assistant", "content": response}]
    full_text = chat.render_chat_template(tokenizer, conversation)
    input_ids = chat.tokenize_rendered(tokenizer, full_text)["input_ids"]
    eval_ids = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)["input_ids"]
    turn_end_id = tokenizer.convert_tokens_to_ids(TURN_END)
    collator = collators.select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        packing=True,
        assistant_message_template=ASSISTANT_HEADER,
        generation_config=GenerationConfig(eos_token_id=[tokenizer.eos_token_id, turn_end_id]),
    )
    batch = collator([{"input_ids": input_ids, "seq_lengths": [len(input_ids)]}])
    (labels,) = batch["labels"].tolist()
    start = len(eval_ids)
    end = input_ids.index(turn_end_id, start)
    assert input_ids[:start] == eval_ids
    assert labels[:start] == [-100] * start
    assert labels[start] == tokenizer.encode(response, add_special_tokens=False)[0]
    assert labels[start : end + 1] == input_ids[start : end + 1]
    assert labels[end + 1 :] == [-100] * (len(input_ids) - end - 1)


def test_halo_offline_grpo_splits_at_the_assistant_turn(halo_tokenizer):
    tokenizer = halo_tokenizer
    pipeline = import_module("halo.data.pipeline.prompt_completion")
    chat = import_module("halo.data.chat_render")
    render = partial(chat.render_chat_template, tokenizer)
    prompt = [{"role": "user", "content": TASK_A_PROMPT}]
    responses = ("The fitted slice satisfies the wing bounds.", "```python\nprint(42)\n```")
    completions = [[{"role": "assistant", "content": response}] for response in responses]
    prompt_text, completion_texts = pipeline.render_prompt_completions(
        render, prompt, [("completions", messages) for messages in completions]
    )
    turn_end_id = tokenizer.convert_tokens_to_ids(TURN_END)
    prompt_ids, completion_ids = pipeline.tokenize_prompt_completions(
        prompt_text,
        completion_texts,
        tokenizer,
        max_prompt_length=None,
        max_completion_length=None,
        truncation_mode="keep_end",
        joint_boundary=False,
        eos_token_ids=frozenset({tokenizer.eos_token_id, turn_end_id}),
    )
    assert prompt_ids[0] == tokenizer.bos_token_id
    for response, messages, text, ids in zip(responses, completions, completion_texts, completion_ids, strict=True):
        full_text = render(prompt + messages)
        assert text == f"{ASSISTANT_HEADER}{response}{TURN_END}\n"
        assert prompt_text + text == full_text
        assert prompt_ids + ids == tokenizer.encode(full_text, add_special_tokens=False)
        assert (prompt_ids + ids).count(tokenizer.bos_token_id) == 1
        assert turn_end_id in ids
