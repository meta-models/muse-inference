# Muse Glimmer 1.5 tokenizer resources

`chat_template.jinja` is the Glimmer 1.5 serving template (SHA-256
`56f88c06ae072bcca8cbc2f13684c07cd90abd2b504d168629ade9350426966e`).
It accepts `low`, `medium`, `high`, and `xhigh` reasoning effort; the default
is `xhigh`. It lists the tool recipients in `# Valid recipients:` sorted by
code point, as the model was trained. Use this template with 1.5, not with
Glimmer 1.0.

`tokenizer.json` and `tokenizer_config.json` are unchanged copies of the
[1.0 resources](../glimmer_1_0/README.md). The o200k pre-tokenizer, vocabulary,
special token IDs, and response parser are shared.

These are tokenizer resources, not model weights or a downloadable checkpoint.
The template can render a JSON-schema prompt hint. The current HTTP server does
not implement constrained JSON decoding and rejects `response_format.type=json_schema`.
