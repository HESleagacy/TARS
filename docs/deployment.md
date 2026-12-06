# Container deployment and Groq migration

## Application stack (Linux, macOS, Windows / Docker Desktop)

Requires Docker Compose 2.24 or newer. The Python APIs use the
multi-architecture `python:3.12-slim` base. PostgreSQL,
Redis and Neo4j run on a private Compose network. No host Python installation is
required. The database ports are not published; API ports bind to loopback only.

1. Copy `.env.example` to `.env`.
2. Fill `TARS_API_KEY`, `POSTGRES_PASSWORD`, `REDIS_PASSWORD`, and
   `NEO4J_PASSWORD` with separate random URL-safe values (24+ characters).
   Set `GROQ_API_KEY` for live analysis. Keep `.env` private.
3. From the repository root:

   ```sh
   docker compose up --build -d
   docker compose logs -f reasoning
   ```

Migrations run once before the database-backed APIs start. Put mission JSON files
in `output/`; inside the replay container their paths are `/app/output/name.json`.
All API requests (including `/docs`) except `/health` require `X-API-Key`:

```sh
curl -H "X-API-Key: YOUR_TARS_API_KEY" \
  http://localhost:8000/api/v1/missions
```

Internal HTTP clients send the key automatically. Existing shell/curl examples
must include the header. Local non-container development can explicitly set
`TARS_REQUIRE_AUTH=false`; never do that on a shared/network-exposed deployment.
For remote access use a TLS reverse proxy with individual operator identity;
the shared API key is service authentication, not per-user authorization.

Run the packaged test suite:

```sh
docker compose --profile test run --rm tests
```

Optional Phoenix: `docker compose --profile observability up -d`, and set
`PHOENIX_ENABLED=true` before recreating the reasoning service. Metadata-only
capture is the safe default; full capture redacts credentials but may still
contain sensitive operational information.

## Groq

Google ADK and Gemini are no longer runtime dependencies. Set `GROQ_API_KEY`,
`GROQ_MODEL` (default `openai/gpt-oss-20b`), and optionally
`GROQ_BASE_URL`, `GROQ_TIMEOUT_SECONDS`, `GROQ_MAX_TOKENS`, `GROQ_TEMPERATURE`.
Groq returns JSON which is validated through the existing advisory-only models.
Rate limits, failed HTTP requests, malformed/truncated output and timeouts return
errors; they never silently substitute fabricated reasoning.
The reasoning health field is now `groq` instead of `gemini`.

## Existing data

Back up existing PostgreSQL and Neo4j volumes before upgrading. Migration `011`
preserves evidence and changes its primary key to `(candidate_id, evidence_id)`.
It adds evaluation comparison context; old evaluations without that context are
excluded from consistency comparisons. The migration is deliberately forward-only.
Re-evaluate/re-run learning to replace prior potentially self-confirming results.
The repaired defaults are `EVALUATION_VERSION=v1.1` and
`LEARNING_VERSION=phase10.v2`; update these in an existing `.env` so old cached
evaluations do not masquerade as repaired scores.

The root Compose project uses **new named volumes**. It does not automatically
copy data from the legacy `docker/docker-compose.yml` project. Export/import
backups explicitly if migrating deployments. Never use `down -v` on data you need.

## Optional PX4 SITL

SITL remains simulation-only and is not part of application startup:

```sh
docker compose -f compose.yaml -f compose.simulation.yaml --profile simulation up --build -d px4-sitl
docker compose -f compose.yaml -f compose.simulation.yaml --profile simulation run --build --rm mission
```

PX4's legacy simulator image is amd64; ARM hosts use Docker emulation, which can
be slow. The mission runner shares only the simulator's network namespace, not
the host's. No privileged mode is needed. Allow the simulator to reach readiness
before running a mission. The app stack does not need amd64 emulation.

Container builds and SITL behavior must be verified on the target Docker engine;
configuration validation alone is not a simulation smoke test.
