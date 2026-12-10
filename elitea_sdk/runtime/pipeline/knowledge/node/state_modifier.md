---
key: node:state_modifier
depends_on: [state_modifier]
---
# state_modifier

Use to build one value from state with a Jinja2 template: format a report, join a list, parse JSON,
reset scratch variables. Use `code` for real logic or several outputs, `llm` for generated text.
It cannot branch.

## How it behaves

- `template` sees the variables in `input`. Standard Jinja2 works (filters, loops, slicing such as
  `{{ s[:10] }}`), plus `from_json`, `base64_to_string`, `split_by_words(n)` and
  `split_by_regex('p')`.
- The result goes into the first `output` variable only, converted to that variable's declared
  type (`dict`/`list` via JSON, `int`, `float`, `bool`).
- **A `list`/`dict` output, `messages` included, needs `| tojson` at the end of the expression.**
  Jinja prints a list or dict in Python form (single quotes, whichever quotes the template uses), which
  is not JSON. The node then keeps the text as a plain string with no error; in `messages` it becomes a
  **user** message and the run returns "No response was returned".
- `variables_to_clean` resets listed variables to their empty value after rendering.

## Example

```yaml
- id: build_report
  type: state_modifier
  input: [title]
  output: [report]
  template: "Title: {{ title }}"
  transition: answer
- id: answer
  type: state_modifier
  input: [report]
  output: [messages]
  template: '{{ [{"role": "assistant", "content": report}] | tojson }}'
  transition: END
```

## Mistakes

- A list or dict without `| tojson` into a `list`/`dict` variable or `messages`: kept as a string.
- Hand-written JSON such as `[{"role": "assistant", "content": "{{ input }}"}]`: breaks when the value
  has a quote or a line break (a webhook body, a model answer). `tojson` escapes them.
- Plain text into `messages`: added as a user message, not an answer (pattern:final_answer).
- More than one `output`: only the first is written, the rest stay empty.
- An output variable declared with the wrong type: the conversion does not happen.
- A `{{ var }}` not listed in `input` renders as nothing.
