"""Every tool declares its MCP annotations.

The rules behind the table:
- Read-only means the tool changes no layer, document, chunk, learned pattern,
  user role or setting. Bookkeeping writes (audit entries, interaction rows,
  receipts, ingestion-run history) do not count. strata_whoami creates the
  caller's user row on its first call, so it counts as a write.
- openWorldHint is True only for the tools that send content to a provider
  that outbound_providers reports (strata_admin_health's outbound list), and
  never with STRATA_LOCAL_ONLY on. Every other tool works on this server's own
  knowledge base, database and local files.
- Read-only tools set only readOnlyHint and openWorldHint; destructiveHint and
  idempotentHint mean something only for tools that write.
- Each tool is marked by its worst case (strata_apply_preset without dry_run).
- Idempotent means a second call with the same arguments has no further
  effect on the data.
"""

from __future__ import annotations

import pytest
from mcp.types import ToolAnnotations

from stratakb.config import Settings

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def _writes(*, destructive: bool, idempotent: bool) -> ToolAnnotations:
    return ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=destructive,
        idempotentHint=idempotent,
        openWorldHint=False,
    )


EXPECTED = {
    "strata_search": READ_ONLY,
    "strata_ask": READ_ONLY,
    "strata_verify": READ_ONLY,
    "strata_get_receipt": READ_ONLY,
    "strata_list_knowledge_layers": READ_ONLY,
    "strata_get_layer_status": READ_ONLY,
    "strata_create_knowledge_layer": _writes(destructive=False, idempotent=True),
    "strata_set_archived_patterns": _writes(destructive=True, idempotent=True),
    "strata_delete_knowledge_layer": _writes(destructive=True, idempotent=True),
    "strata_ingest_documents": _writes(destructive=True, idempotent=True),
    "strata_apply_preset": _writes(destructive=True, idempotent=True),
    "strata_feedback": _writes(destructive=False, idempotent=False),
    "strata_learning_stats": READ_ONLY,
    "strata_reset_learning": _writes(destructive=True, idempotent=True),
    "strata_admin_health": READ_ONLY,
    "strata_admin_audit_log": READ_ONLY,
    "strata_whoami": _writes(destructive=False, idempotent=True),
    "strata_admin_list_users": READ_ONLY,
    "strata_admin_update_role": _writes(destructive=True, idempotent=True),
    "strata_db_schema": READ_ONLY,
    "strata_db_vector_stats": READ_ONLY,
    "strata_db_sample_chunks": READ_ONLY,
    "strata_db_query": READ_ONLY,
    "strata_db_explain": READ_ONLY,
}


EMBEDDING_TOOLS = {
    "strata_search",
    "strata_ask",
    "strata_ingest_documents",
    "strata_apply_preset",
}


def _settings(**overrides) -> Settings:
    """Settings with no outbound provider, whatever the shell or config files hold."""
    values = {
        "readonly_database_url": "postgresql://ro:x@127.0.0.1:1/db",
        "anthropic_api_key": "",
        "openai_api_key": "",
        "query_rewrite_provider": "anthropic",
        "query_rewrite_base_url": "",
        "embedding_backend": "local",
        "embedding_base_url": "",
        "strata_local_only": False,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


async def _tools(settings: Settings):
    """All tools of a server built from `settings` (no database needed)."""
    from stratakb import mcp_server

    return await mcp_server.build_server(settings).list_tools()


def _open_world(tools) -> set[str]:
    return {tool.name for tool in tools if tool.annotations.openWorldHint is True}


@pytest.fixture
async def tools(no_sdk_env):
    """All tools of a server built with the default settings and the SQL tools registered."""
    return await _tools(_settings())


async def test_every_tool_has_the_expected_annotations(tools):
    assert len(tools) == 24
    assert {tool.name: tool.annotations for tool in tools} == EXPECTED


async def test_read_only_tools_set_no_write_hints(tools):
    for tool in tools:
        assert tool.annotations is not None, tool.name
        if tool.annotations.readOnlyHint is True:
            assert tool.annotations.destructiveHint is None, tool.name
            assert tool.annotations.idempotentHint is None, tool.name


async def test_no_tool_is_open_world_by_default(tools):
    for tool in tools:
        assert tool.annotations is not None, tool.name
        assert tool.annotations.openWorldHint is False, tool.name


async def test_outbound_embeddings_open_the_embedding_tools(no_sdk_env):
    tools = await _tools(_settings(embedding_backend="openai", openai_api_key="sk-test"))

    assert _open_world(tools) == EMBEDDING_TOOLS
    for tool in tools:
        expected = EXPECTED[tool.name]
        if tool.name in EMBEDDING_TOOLS:
            expected = expected.model_copy(update={"openWorldHint": True})
        assert tool.annotations == expected, tool.name


async def test_outbound_rewrite_opens_only_strata_ask(no_sdk_env):
    tools = await _tools(_settings(anthropic_api_key="sk-ant-test"))

    assert _open_world(tools) == {"strata_ask"}


async def test_loopback_embedding_server_keeps_tools_closed(no_sdk_env):
    tools = await _tools(
        _settings(embedding_backend="openai", embedding_base_url="http://127.0.0.1:8000/v1")
    )

    assert _open_world(tools) == set()


async def test_local_only_keeps_every_tool_closed(no_sdk_env):
    settings = _settings(
        embedding_backend="openai",
        openai_api_key="sk-test",
        anthropic_api_key="sk-ant-test",
        strata_local_only=True,
    )

    assert _open_world(await _tools(settings)) == set()


async def test_marking_leaves_other_servers_closed(no_sdk_env):
    await _tools(_settings(embedding_backend="openai", openai_api_key="sk-test"))

    assert _open_world(await _tools(_settings())) == set()
