---
key: pattern:code_client
depends_on: [code]
---
# elitea_client in a code node

`elitea_client` is ready in every code node; never import or create it. Calls return plain values;
check `error` keys and wrap calls that raise in `try`. Never put a secret value in state or output.

## Files (artifacts)

`bucket = elitea_client.artifact("name")` (creates the bucket when it is missing), then:

- `bucket.create(file, data)`: write or overwrite (`str`/`bytes`) → `{"filepath", ...}` or `{"error"}`.
- `bucket.get(file)`: the content as text (an error comes back as text; `""` when empty).
- `bucket.get_content_bytes(file)`: raw `bytes` (images, PDF, Excel) or `{"error"}`.
- `bucket.append(file, data)`: add to the end; creates the file when missing.
- `bucket.delete(file)` → `{"message"}` or `{"error"}`.
- `bucket.list(prefix="folder/", return_as_string=False)` → `{"total", "rows"}`; the default is a string.

Lower level: `bucket_exists(b)`, `create_bucket(b)`, `list_artifacts(b)`, `create_artifact(b, file, data)`,
`download_artifact(b, file)` (bytes), `delete_artifact(b, file)`, and the S3 form
`list_artifacts_s3(b, prefix)`, `upload_artifact_s3(b, key, data)`, `download_artifact_s3(b, key)`,
`delete_artifact_s3(b, key)`, `head_artifact_s3(b, key)` → `{"exists": ...}`.

## Secrets

- `elitea_client.unsecret("name")`: a secret of this project, or `None`.
- `elitea_client.get_private_project_secret("name", default=None)`: the running user's own secret
  (personal project, "Allow external access" on). Without `default` it raises a `PrivateSecretError`:
  `NoPersonalProject` (schedules and webhooks have no user), `PrivateSecretNotShared` or `PrivateSecretNotFound`.

## User, agents and MCP

- `get_user_data()`: the running user (`name`, `email`, `id`); raises `ApiDetailsRequestError`.
- `get_list_of_apps()` → `[{"name", "id"}]`; `get_app_details(app_id)`;
  `get_app_version_details(app_id, version_id)`.
- `get_mcp_toolkits()`: the MCP servers and tools of the project.
- `mcp_tool_call({"server": s, "params": {"name": tool, "arguments": {...}}})`: the tool result.

Prefer a `toolkit`, `mcp` or `agent` node for a single call; use the client when code needs a loop,
a fallback or exact data handling.

```python
try:
    key = elitea_client.get_private_project_secret("jira_token")
    status = "ok"
except PrivateSecretError as error:
    key, status = None, f"secret missing: {error}"
{"auth_status": status}
```

- Governed runs: every `elitea_client` call raises `PermissionError`; use the agent's toolkits instead.
