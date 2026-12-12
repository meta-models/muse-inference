import hashlib

import pytest
from jinja2 import TemplateError
from muse_inference.config import load_settings
from muse_inference.resources import resource_path
from transformers import AutoTokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(resource_path("tokenizers/glimmer_1_5"), local_files_only=True)


def prompt(tokenizer, messages=None, **kwargs):
    return tokenizer.apply_chat_template(
        messages or [{"role": "user", "content": "Hello"}], tokenize=False,
        current_date="2026-09-02", add_generation_prompt=True, **kwargs,
    )


@pytest.mark.parametrize(("effort", "strength"), [(None, 512), ("low", 16), ("medium", 32), ("high", 256), ("xhigh", 512)])
def test_reasoning_ladder(tokenizer, effort, strength):
    rendered = prompt(tokenizer, **({"reasoning_effort": effort} if effort else {}))
    assert f"Reasoning strength: {strength}." in rendered
    assert rendered.endswith("<|start|>assistant")


def test_model_specific_efforts(tokenizer):
    with pytest.raises(TemplateError, match="Unsupported reasoning_effort"):
        prompt(tokenizer, reasoning_effort="minimal")
    efforts = ["low", "medium", "high", "xhigh"]
    assert load_settings({}, model_defaults={"reasoning_efforts": efforts}).reasoning_efforts == efforts
    assert load_settings({}).reasoning_efforts == ["low", "medium", "high"]


def test_o200k_and_response_parser(tokenizer):
    assert tokenizer.tokenize("HelloWorld") == ["Hello", "World"]
    assert tokenizer.tokenize("don't") == ["don't"]
    assert tokenizer.convert_tokens_to_ids(["<|eom|>", "<|eot|>"]) == [200007, 200008]
    result = tokenizer.parse_response(
        " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer<|eot|>",
        prefix=prompt(tokenizer),
    )
    assert result == {"role": "assistant", "reasoning_content": "plan", "content": "answer"}


def test_structured_output_and_multimodal_prompt(tokenizer):
    rendered = prompt(
        tokenizer,
        [{"role": "user", "content": [{"type": "image_url"}, {"type": "video"}, {"type": "text", "text": "Describe."}]}],
        response_format={"type": "json_schema", "json_schema": {"name": "caption", "schema": {"type": "string"}}},
    )
    assert '<|patch|><|video|>Describe.' in rendered
    assert 'must adhere to the following json schema: {"type": "string"}' in rendered


@pytest.mark.parametrize("response_format", [
    None,
    {"type": "json_object"},
    "invalid",
    {"type": "json_schema"},
    {"type": "json_schema", "json_schema": {"name": "answer"}},
    {"type": "json_schema", "json_schema": {"name": "answer", "schema": None}},
    {"type": "json_schema", "json_schema": {"name": "answer", "schema": "not-a-dict"}},
], ids=["none", "json-object", "invalid-format", "no-json-schema", "missing-schema", "null-schema", "string-schema"])
def test_response_format_without_schema_mapping_is_noop(tokenizer, response_format):
    assert prompt(tokenizer, response_format=response_format) == prompt(tokenizer)


def test_tool_call_and_result(tokenizer):
    rendered = prompt(tokenizer, [
        {"role": "user", "content": "Look up 42."},
        {"role": "assistant", "tool_calls": [{"id": "a", "type": "function", "function": {
            "name": "lookup", "arguments": {"number": 42},
        }}]},
        {"role": "tool", "tool_call_id": "a", "content": "found"},
    ], tools=[{"type": "function", "function": {"name": "lookup", "description": "Look up a number"}}])
    assert '<atem:invoke name="lookup">\n<atem:parameter name="number">42</atem:parameter>' in rendered
    assert '<tool_output name="lookup">\nfound\n</tool_output>' in rendered


# The Glimmer 1.5 serving template; change this pin only together with the template.
TEMPLATE_SHA256 = "56f88c06ae072bcca8cbc2f13684c07cd90abd2b504d168629ade9350426966e"


def test_template_is_the_pinned_serving_template():
    template = resource_path("tokenizers/glimmer_1_5/chat_template.jinja").read_bytes()
    assert hashlib.sha256(template).hexdigest() == TEMPLATE_SHA256


def test_valid_recipients_are_sorted_by_code_point(tokenizer):
    def namespace(name):
        return {"type": "namespace", "name": name, "description": name,
                "tools": [{"type": "function", "function": {"name": "run", "description": "Run"}}]}

    rendered = prompt(tokenizer, tools=[
        namespace("image_view"),
        {"type": "function", "function": {"name": "lookup", "description": "Look up a number"}},
        namespace("bash"),
        namespace("browser"),
    ])
    assert ('# Valid recipients: "self", "commentary", "[func_name] (e.g., lookup)", '
            '"bash.*", "browser.*", "image_view.*", "user".') in rendered
