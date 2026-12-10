# Links

URLs the client provided. **No secrets**: no passwords, tokens or API keys here. For credentials,
write only the name of the environment variable in the notes (values live in the git-ignored `.env`).

| Name | URL | What it is | Access notes |
|---|---|---|---|
| Web app (staging) | <https://staging.example.com> | Chat UI of the system under test | Test account via env `<CO>_USER` / `<CO>_PASS`; VPN: yes/no |
| API docs | <https://api.example.com/docs> | OpenAPI / Swagger | Public |
| Dashboard | <https://example.com/dashboard> | Traces / metrics (LangSmith, Langfuse, ...) | Read-only invite pending |

Notes:

- Only URLs the owner authorised for testing may be used for live runs (see the authorisation record in `QA/discovery.md`).
- Production URLs are listed for reference; do not test them unless explicitly authorised.
