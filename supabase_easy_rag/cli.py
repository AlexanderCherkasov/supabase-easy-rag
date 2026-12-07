from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import typer
from rich import print as rprint
from rich.console import Console
from rich.table import Table

from supabase_easy_rag.config import EasyRagConfig
from supabase_easy_rag.client import EasyRagClient
from supabase_easy_rag.providers.base import BaseEmbeddingProvider

app = typer.Typer(
    name="easy-rag",
    help="Supabase Easy RAG - Zero-service_role Hybrid Vector + Full-Text Search Engine (RLS + Scoped API Tokens)",
    add_completion=False,
)
console = Console()


def _make_client(
    user_jwt: str | None = None,
    kb_token: str | None = None,
    tenant_id: str | None = None,
    scope_id: str | None = None,
) -> EasyRagClient:
    """Execution-layer helper — chooses embedding connector and creates a zero-service_role client."""
    cfg = EasyRagConfig.from_env()
    emb: BaseEmbeddingProvider | None = None
    if cfg.embedding.api_key and cfg.embedding.model and cfg.embedding.endpoint:
        if "openai.azure.com" in cfg.embedding.endpoint or "services.ai.azure.com" in cfg.embedding.endpoint:
            from supabase_easy_rag.providers.azure import AzureEmbeddingProvider

            emb = AzureEmbeddingProvider(
                api_key=cfg.embedding.api_key,
                endpoint=cfg.embedding.endpoint,
                model=cfg.embedding.model,
            )
        else:
            from supabase_easy_rag.providers.openai import OpenAIEmbeddingProvider

            emb = OpenAIEmbeddingProvider(
                api_key=cfg.embedding.api_key,
                model=cfg.embedding.model,
                base_url=cfg.embedding.endpoint,
            )
    resolved_jwt = None if kb_token else (user_jwt or cfg.user_jwt)
    return EasyRagClient(
        embedding_provider=emb,
        config=cfg,
        user_jwt=resolved_jwt,
        kb_token=kb_token if kb_token is not None else (None if resolved_jwt else cfg.knowledgebase_access_token or None),
        tenant_id=tenant_id if tenant_id is not None else cfg.tenant_id,
        scope_id=scope_id if scope_id is not None else cfg.scope_id,
    )


@app.command("init-sql")
def init_sql(
    output_dir: Path | None = typer.Option(
        None, "--output", "-o", help="Directory to export Supabase migrations to (e.g. supabase/migrations)"
    ),
):
    """Print or export the Supabase migration SQL files ready for `supabase db push`."""
    from supabase_easy_rag.sql_files import sql_paths

    paths = sql_paths()
    contents = [(p.name, p.read_text(encoding="utf-8")) for p in paths]

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, text in contents:
            (output_dir / name).write_text(text, encoding="utf-8")
        rprint(f"[bold green]✓ Supabase migrations saved to {output_dir} (run `supabase db push`)[/bold green]")
    else:
        print("\n\n".join(text for _, text in contents))


@app.command("sync")
def sync_docs(
    directory: Path = typer.Argument(..., help="Path to markdown files directory"),
    user_jwt: str | None = typer.Option(
        None, "--user-jwt", help="Supabase Auth user JWT (defaults to SUPABASE_USER_JWT / SUPABASE_ACCESS_TOKEN)"
    ),
    pattern: str | None = typer.Option(None, "--pattern", "-p", help="Filter files by substring"),
    limit: int | None = typer.Option(None, "--limit", "-l", help="Limit number of files to process"),
    owner_id: str | None = typer.Option(
        None, "--owner-id", help="Owner UUID for RLS (documents.owner_id). Overrides metadata."
    ),
    tenant_id: str | None = typer.Option(None, "--tenant-id", help="Target tenant UUID (omit for global KB)"),
    scope_id: str | None = typer.Option(None, "--scope-id", help="Optional precision RBAC scope UUID"),
    public: bool = typer.Option(
        False, "--public", help="Make documents global/public (owner_id=NULL, requires KB admin JWT in multitenant DB)"
    ),
):
    """Sync a directory of Markdown files into Supabase RAG database under RLS."""
    rprint(f"[bold blue]Starting RLS sync for directory:[/bold blue] {directory}")
    client = _make_client(user_jwt=user_jwt, tenant_id=tenant_id, scope_id=scope_id)
    result = client.sync_directory(
        source_dir=directory,
        pattern=pattern,
        limit=limit,
        owner_id=owner_id,
        visibility="public" if public else "private",
        tenant_id=tenant_id,
        scope_id=scope_id,
    )

    rprint("[bold green]✓ Sync Completed![/bold green]")
    rprint(f"Files seen: {result.get('files_seen')}")
    rprint(f"Files changed/synced: {result.get('files_changed')}")


@app.command("query")
def query_rag(
    query_string: str = typer.Argument(..., help="Search query string"),
    user_jwt: str | None = typer.Option(
        None, "--user-jwt", help="Supabase Auth user JWT for RLS mode"
    ),
    kb_token: str | None = typer.Option(
        None, "--kb-token", "-t", help="Scoped static API token (kb_live_...) for headless mode"
    ),
    mode: str = typer.Option("hybrid", "--mode", "-m", help="Search mode: hybrid, vector, fts"),
    match_count: int = typer.Option(5, "--count", "-c", help="Number of results"),
    tenant_id: str | None = typer.Option(None, "--tenant-id", help="Optional tenant UUID filter"),
    scope_id: str | None = typer.Option(None, "--scope-id", help="Optional scope UUID filter"),
    rrf_k: int = typer.Option(60, "--rrf-k", help="RRF smoothing constant k (default 60)"),
    vector_weight: float = typer.Option(1.0, "--vector-weight", help="RRF vector component weight"),
    text_weight: float = typer.Option(1.0, "--text-weight", help="RRF lexical component weight"),
    fts_config: str = typer.Option("english", "--fts-config", help="Text search config (e.g. english, russian, simple)"),
    min_similarity: float | None = typer.Option(None, "--min-similarity", help="Minimum cosine vector similarity threshold"),
    candidate_count: int | None = typer.Option(None, "--candidate-count", help="Oversampling candidate count"),
    model: str | None = typer.Option(None, "--model", help="Filter search results by embedding model name"),
    facet_all: list[str] | None = typer.Option(None, "--facet-all", help="Require ALL listed facet keys (repeatable)"),
    facet_any: list[str] | None = typer.Option(
        None, "--facet-any", help="Require AT LEAST ONE key from a comma-separated group (repeatable for AND of OR-groups)"
    ),
    facet_none: list[str] | None = typer.Option(None, "--facet-none", help="Exclude documents with these facet keys (repeatable)"),
    facet_prefer: list[str] | None = typer.Option(None, "--facet-prefer", help="Soft-boost documents with these facet keys (repeatable)"),
):
    """Query the Supabase RAG engine via RLS (--user-jwt) or scoped API token (--kb-token)."""
    from supabase_easy_rag.core.filters import FacetFilter

    client = _make_client(user_jwt=user_jwt, kb_token=kb_token, tenant_id=tenant_id, scope_id=scope_id)

    any_groups = [
        [k.strip() for k in grp.split(",") if k.strip()]
        for grp in (facet_any or [])
    ]
    ff = FacetFilter(
        all_keys=facet_all or (),
        any_groups=any_groups,
        none_keys=facet_none or (),
        prefer_keys=facet_prefer or (),
    )
    facet_filter = ff if not ff.is_empty() else None

    if mode == "vector":
        results = client.search_vector(
            query_string,
            kb_token=kb_token,
            match_count=match_count,
            facet_filter=facet_filter,
            min_vector_similarity=min_similarity,
            model_name=model,
        )
    elif mode == "fts":
        results = client.search_fts(
            query_string,
            kb_token=kb_token,
            match_count=match_count,
            facet_filter=facet_filter,
            fts_config=fts_config,
        )
    else:
        results = client.search_hybrid(
            query_string,
            kb_token=kb_token,
            match_count=match_count,
            facet_filter=facet_filter,
            candidate_count=candidate_count,
            rrf_k=rrf_k,
            vector_weight=vector_weight,
            text_weight=text_weight,
            fts_config=fts_config,
            min_vector_similarity=min_similarity,
            model_name=model,
        )

    auth_label = "TOKEN" if (kb_token or client.kb_token) else "RLS"
    table = Table(title=f"RAG Search Results ({mode.upper()} / {auth_label})")
    table.add_column("Score", style="cyan", no_wrap=True)
    table.add_column("Ranks (V/T)", style="blue", no_wrap=True)
    table.add_column("Title", style="magenta")
    table.add_column("Section", style="green")
    table.add_column("Excerpt", style="yellow")

    for item in results:
        score = f"{item.hybrid_score or item.vector_score or item.text_score or 0.0:.4f}"
        vr = str(item.vector_rank) if item.vector_rank is not None else "-"
        tr = str(item.text_rank) if item.text_rank is not None else "-"
        table.add_row(
            score,
            f"V:{vr} / T:{tr}",
            item.document_title,
            item.section_title or "-",
            item.chunk_text[:100] + "...",
        )

    console.print(table)


@app.command("create-token")
def create_token(
    name: str = typer.Argument(..., help="Descriptive token name"),
    user_jwt: str | None = typer.Option(
        None, "--user-jwt", help="KB Admin Supabase Auth JWT (app_metadata.is_kb_admin=true)"
    ),
    expires_in_days: int | None = typer.Option(None, "--expires-days", help="Expiry in days"),
    tenant_id: str | None = typer.Option(None, "--tenant-id", help="Lock token to a specific tenant UUID (omit = global only)"),
    scope_id: str | None = typer.Option(None, "--scope-id", help="Optional precision scope UUID lock"),
    exclude_global: bool = typer.Option(False, "--exclude-global", help="Prevent tenant-locked token from reading global KB"),
    allowed_category: list[str] | None = typer.Option(None, "--allowed-category", help="Allowed top_level_category (repeatable)"),
):
    """Create a scoped static API token via KB-admin RPC (zero service_role)."""
    client = _make_client(user_jwt=user_jwt)
    expires_at = None
    if expires_in_days is not None:
        if expires_in_days <= 0:
            raise typer.BadParameter("--expires-days must be greater than zero")
        expires_at = (datetime.now(timezone.utc) + timedelta(days=expires_in_days)).isoformat()
    raw_token, row = client.create_token(
        name=name,
        expires_at=expires_at,
        tenant_id=tenant_id,
        scope_id=scope_id,
        include_global=not exclude_global,
        allowed_categories=allowed_category,
    )

    rprint("[bold green]✓ Token Created Successfully![/bold green]")
    rprint(f"[bold yellow]Token Secret (save once):[/bold yellow] {raw_token}")
    rprint(f"Token ID: {row.get('id')}")


@app.command("revoke-token")
def revoke_token(
    target: str = typer.Argument(..., help="Token UUID or token_name to revoke"),
    user_jwt: str | None = typer.Option(
        None, "--user-jwt", help="KB Admin Supabase Auth JWT (app_metadata.is_kb_admin=true)"
    ),
):
    """Revoke a static API token via KB-admin RPC (zero service_role)."""
    client = _make_client(user_jwt=user_jwt)
    revoked = client.revoke_token(target)
    if revoked:
        rprint(f"[bold green]✓ Token '{target}' revoked.[/bold green]")
    else:
        rprint(f"[bold yellow]No active token matched '{target}'.[/bold yellow]")


@app.command("list-tokens")
def list_tokens(
    user_jwt: str | None = typer.Option(
        None, "--user-jwt", help="KB Admin Supabase Auth JWT (app_metadata.is_kb_admin=true)"
    ),
    tenant_id: str | None = typer.Option(None, "--tenant-id", help="Filter tokens by tenant UUID"),
):
    """List scoped static API tokens via KB-admin RPC (zero service_role)."""
    client = _make_client(user_jwt=user_jwt)
    tokens = client.list_tokens(tenant_id=tenant_id)

    table = Table(title="Scoped RAG Access Tokens")
    table.add_column("ID", style="cyan")
    table.add_column("Name", style="magenta")
    table.add_column("Tenant", style="blue")
    table.add_column("Scope", style="blue")
    table.add_column("Categories", style="white")
    table.add_column("Active", style="green")
    table.add_column("Last Used", style="yellow")

    for tok in tokens:
        cats = ", ".join(tok.get("allowed_categories") or []) or "default (no system)"
        table.add_row(
            str(tok.get("id")),
            str(tok.get("token_name")),
            str(tok.get("tenant_id") or "Global"),
            str(tok.get("scope_id") or "-"),
            cats,
            "Yes" if tok.get("is_active") else "No",
            str(tok.get("last_used_at") or "Never"),
        )

    console.print(table)


@app.command("list-indexes")
def list_indexes(
    user_jwt: str | None = typer.Option(
        None, "--user-jwt", help="Supabase Auth user JWT (defaults to SUPABASE_USER_JWT / SUPABASE_ACCESS_TOKEN)"
    ),
    tenant_id: str | None = typer.Option(None, "--tenant-id", help="Filter vector indexes by tenant UUID"),
):
    """List active partial HNSW vector indexes (read-only under authenticated RLS)."""
    client = _make_client(user_jwt=user_jwt)
    indexes = client.list_vector_indexes(tenant_id=tenant_id)

    table = Table(title="PostgreSQL Vector Indexes (knowledgebase.chunks)")
    table.add_column("Index Name", style="cyan")
    table.add_column("Tenant ID", style="blue")
    table.add_column("Dimension", style="magenta")
    table.add_column("Global", style="green")
    table.add_column("Definition", style="yellow")

    for idx in indexes:
        table.add_row(
            str(idx.get("index_name")),
            str(idx.get("tenant_id") or "-"),
            str(idx.get("dimension") or "Unknown"),
            "Yes" if idx.get("is_global") else "No",
            str(idx.get("index_def")),
        )

    console.print(table)


@app.command("bench-qwen")
def bench_qwen():
    """Run full benchmark for Qwen3-Embedding-0.6B (MLX INT8+BF16) on local Supabase."""
    from eval.qwen_mlx_local_eval import run_qwen_benchmark

    run_qwen_benchmark()


if __name__ == "__main__":
    app()
