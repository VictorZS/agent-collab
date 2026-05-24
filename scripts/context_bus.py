#!/usr/bin/env python3
"""
ContextBus — Redis pub/sub + ChromaDB + context compression.

Shared KV store, message queue, and memory layer for two-agent collaboration.
Supports both sync (redis-py) and async (aioredis) access patterns.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
_CHROMA_AVAILABLE = False
_REDIS_AVAILABLE = False
_REDIS_ASYNC_AVAILABLE = False

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    _CHROMA_AVAILABLE = True
except ImportError:
    logger.warning("ChromaDB not installed — pip install chromadb")

try:
    import redis
    _REDIS_AVAILABLE = True
except ImportError:
    logger.warning("redis not installed — pip install redis")

try:
    import aioredis
    _REDIS_ASYNC_AVAILABLE = True
except ImportError:
    logger.info("aioredis not installed, using sync redis. pip install aioredis for async")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
CHROMA_DIR = os.getenv("CHROMA_DIR", os.path.expanduser("~/.hermes/agent-collab/chromadb"))

CONTEXT_BUDGET_TOKENS = 120_000
COMPRESS_AT_RATIO = 0.70
TOOL_RESULT_SUMMARIZE_THRESHOLD = 20_000
TOOL_RESULT_SUMMARIZE_MAX = 500  # summary max chars stored in Redis ref


def _now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: 1 token ≈ 4 chars for mixed Chinese/English."""
    return len(text) // 4


# ---------------------------------------------------------------------------
# ChromaDB wrapper
# ---------------------------------------------------------------------------

class ChromaStore:
    """Thread-safe ChromaDB wrapper for tool-result and session persistence."""

    def __init__(self, persist_dir: str = CHROMA_DIR):
        self.persist_dir = persist_dir
        self._client = None
        self._lock = threading.Lock()
        self._initialized = False

    def _ensure_init(self):
        if self._initialized:
            return
        if not _CHROMA_AVAILABLE:
            return
        with self._lock:
            if self._initialized:
                return
            try:
                os.makedirs(self.persist_dir, exist_ok=True)
                self._client = chromadb.Client(ChromaSettings(
                    persist_directory=self.persist_dir,
                    anonymized_telemetry=False,
                ))
                self._initialized = True
                logger.info(f"[Chroma] Initialized at {self.persist_dir}")
            except Exception as e:
                logger.error(f"[Chroma] Init failed: {e}")

    def upsert(
        self,
        collection_name: str,
        chunk_id: str,
        document: str,
        metadata: Dict,
    ) -> bool:
        self._ensure_init()
        if self._client is None:
            return False
        with self._lock:
            try:
                coll = self._client.get_or_create_collection(collection_name)
                coll.add(
                    documents=[document],
                    embeddings=[[0.0] * 1536],
                    ids=[chunk_id],
                    metadatas=[metadata],
                )
                return True
            except Exception as e:
                logger.error(f"[Chroma] upsert error: {e}")
                return False

    def query_raw(
        self, collection_name: str, filter_metadata: Dict, top_k: int = 5
    ) -> List[Dict]:
        self._ensure_init()
        if self._client is None:
            return []
        try:
            coll = self._client.get_or_create_collection(collection_name)
            results = coll.query(
                query_texts=[""],
                n_results=top_k,
                where=filter_metadata,
                include=["metadatas"],
            )
            return results.get("metadatas", [[]])[0]
        except Exception as e:
            logger.error(f"[Chroma] query error: {e}")
            return []

    def delete_collection(self, collection_name: str) -> None:
        self._ensure_init()
        if self._client is None:
            return
        try:
            self._client.delete_collection(collection_name)
            logger.info(f"[Chroma] Deleted collection: {collection_name}")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# ContextSnapshot
# ---------------------------------------------------------------------------

@dataclass
class ContextSnapshot:
    session_id: str
    ts: str
    a_messages: List[Dict]
    b_messages: List[Dict]
    shared_kv: Dict[str, Any]
    compression_checkpoint: Optional[Dict] = None
    turn: int = 0
    state: str = "IDLE"


# ---------------------------------------------------------------------------
# ContextBus
# ---------------------------------------------------------------------------

class ContextBus:
    """
    Central bus for two-agent collaboration.

    Features:
    - Redis pub/sub for real-time event streaming
    - Redis List (LPUSH/BRPOP) for message queues
    - Redis Hash for shared KV
    - ChromaDB for long-term tool-result and session persistence
    - Token-budget-aware context compression
    - Async-first API with sync fallbacks
    - Context manager (close on exit)
    - Session-level isolation (all keys namespaced by session_id)
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        redis_host: str = REDIS_HOST,
        redis_port: int = REDIS_PORT,
        redis_db: int = REDIS_DB,
        chroma_dir: str = CHROMA_DIR,
        budget_tokens: int = CONTEXT_BUDGET_TOKENS,
        compress_at_ratio: float = COMPRESS_AT_RATIO,
        summarize_threshold: int = TOOL_RESULT_SUMMARIZE_THRESHOLD,
    ):
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.budget_tokens = budget_tokens
        self.compress_at_ratio = compress_at_ratio
        self.summarize_threshold = summarize_threshold

        # Components
        self._chroma = ChromaStore(chroma_dir)
        self._redis_sync = self._init_redis_sync(redis_host, redis_port, redis_db)
        self._pubsub = None

        # Key names (all namespaced by session_id)
        ns = f"collab:{self.session_id}"
        self._kv_key = f"{ns}:kv"
        self._a_queue = f"{ns}:queue_a"
        self._b_queue = f"{ns}:queue_b"
        self._ctx_a = f"{ns}:ctx_a"
        self._ctx_b = f"{ns}:ctx_b"
        self._checkpoint = f"{ns}:checkpoint"
        self._state_key = f"{ns}:state"
        self._turn_key = f"{ns}:turn"
        self._all_keys = [
            self._kv_key, self._a_queue, self._b_queue,
            self._ctx_a, self._ctx_b, self._checkpoint,
            self._state_key, self._turn_key,
        ]

        # SSE callbacks
        self._sse_cbs: List[Callable[[Dict], None]] = []
        self._total_tokens = 0
        self._turn = 0

        # Init Redis
        self._ensure_redis_init()

    # --------------------------------------------------------------------------
    # Redis init helpers
    # --------------------------------------------------------------------------

    def _init_redis_sync(self, host: str, port: int, db: int):
        if not _REDIS_AVAILABLE:
            return None
        try:
            pool = redis.ConnectionPool(
                host=host, port=port, db=db,
                decode_responses=True, max_connections=20,
            )
            r = redis.Redis(connection_pool=pool)
            r.ping()
            logger.info(f"[ContextBus] Redis connected: {host}:{port}")
            return r
        except Exception as e:
            logger.error(f"[ContextBus] Redis connection failed: {e}")
            return None

    def _ensure_redis_init(self):
        if self._redis_sync is None:
            raise RuntimeError("Redis not available. Start redis-server first.")
        # Ensure default values
        self._redis_sync.hset(self._kv_key, mapping={})
        self._redis_sync.setnx(self._turn_key, 0)
        self._redis_sync.setnx(self._state_key, "IDLE")

    # --------------------------------------------------------------------------
    # Context manager
    # --------------------------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # --------------------------------------------------------------------------
    # SSE event emission
    # --------------------------------------------------------------------------

    def _emit(self, channel: str, data: Dict) -> None:
        if self._redis_sync is None:
            return
        try:
            payload = json.dumps(data, ensure_ascii=False)
            self._redis_sync.publish(channel, payload)
        except Exception as e:
            logger.warning(f"[ContextBus] emit error: {e}")
        for cb in self._sse_cbs:
            try:
                cb(data)
            except Exception as e:
                logger.warning(f"[ContextBus] SSE callback error: {e}")

    def on_sse_event(self, cb: Callable[[Dict], None]) -> None:
        self._sse_cbs.append(cb)

    def subscribe(self, channel: str) -> Optional[Any]:
        """Subscribe to a Redis channel (returns pubsub object or None)."""
        if self._redis_sync is None:
            return None
        ps = self._redis_sync.pubsub(ignore_subscribe_messages=True)
        ps.subscribe(channel)
        return ps

    # --------------------------------------------------------------------------
    # Shared KV (Redis Hash)
    # --------------------------------------------------------------------------

    def kv_set(self, key: str, value: Any) -> None:
        if self._redis_sync is None:
            return
        self._redis_sync.hset(self._kv_key, key, json.dumps(value, ensure_ascii=False))

    def kv_get(self, key: str, default: Any = None) -> Any:
        if self._redis_sync is None:
            return default
        v = self._redis_sync.hget(self._kv_key, key)
        if v is None:
            return default
        try:
            return json.loads(v)
        except (json.JSONDecodeError, TypeError):
            return v

    def kv_get_all(self) -> Dict[str, Any]:
        if self._redis_sync is None:
            return {}
        raw = self._redis_sync.hgetall(self._kv_key)
        result = {}
        for k, v in raw.items():
            try:
                result[k] = json.loads(v)
            except (json.JSONDecodeError, TypeError):
                result[k] = v
        return result

    # --------------------------------------------------------------------------
    # Message queues (Redis List — LPUSH/BRPOP)
    # --------------------------------------------------------------------------

    def send_to_a(self, msg: Dict) -> None:
        if self._redis_sync is None:
            return
        payload = json.dumps(msg, ensure_ascii=False)
        self._redis_sync.lpush(self._a_queue, payload)
        self._emit(f"{self.session_id}:a_to_b", {**msg, "direction": "to_a"})

    def send_to_b(self, msg: Dict) -> None:
        if self._redis_sync is None:
            return
        payload = json.dumps(msg, ensure_ascii=False)
        self._redis_sync.lpush(self._b_queue, payload)
        self._emit(f"{self.session_id}:b_to_a", {**msg, "direction": "to_b"})

    def recv_from_a(self, timeout: float = 5.0) -> Optional[Dict]:
        if self._redis_sync is None:
            return None
        result = self._redis_sync.brpop(self._a_queue, timeout=timeout)
        if result:
            try:
                return json.loads(result[1])
            except json.JSONDecodeError:
                return None
        return None

    def recv_from_b(self, timeout: float = 5.0) -> Optional[Dict]:
        if self._redis_sync is None:
            return None
        result = self._redis_sync.brpop(self._b_queue, timeout=timeout)
        if result:
            try:
                return json.loads(result[1])
            except json.JSONDecodeError:
                return None
        return None

    # --------------------------------------------------------------------------
    # Context storage per agent (Redis String with TTL)
    # --------------------------------------------------------------------------

    def store_context_a(self, messages: List[Dict]) -> None:
        if self._redis_sync is None:
            return
        self._redis_sync.set(
            self._ctx_a,
            json.dumps(messages, ensure_ascii=False),
            ex=7200,  # 2h TTL
        )

    def store_context_b(self, messages: List[Dict]) -> None:
        if self._redis_sync is None:
            return
        self._redis_sync.set(
            self._ctx_b,
            json.dumps(messages, ensure_ascii=False),
            ex=7200,
        )

    def load_context_a(self) -> List[Dict]:
        if self._redis_sync is None:
            return []
        raw = self._redis_sync.get(self._ctx_a)
        if raw:
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                pass
        return []

    def load_context_b(self) -> List[Dict]:
        if self._redis_sync is None:
            return []
        raw = self._redis_sync.get(self._ctx_b)
        if raw:
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                pass
        return []

    # --------------------------------------------------------------------------
    # State machine helpers
    # --------------------------------------------------------------------------

    def set_state(self, state: str) -> None:
        if self._redis_sync is None:
            return
        self._redis_sync.set(self._state_key, state)
        self._emit(f"{self.session_id}:events", {"type": "state_change", "state": state, "ts": _now()})

    def get_state(self) -> str:
        if self._redis_sync is None:
            return "IDLE"
        return self._redis_sync.get(self._state_key) or "IDLE"

    def incr_turn(self) -> int:
        if self._redis_sync is None:
            return 0
        t = self._redis_sync.incr(self._turn_key)
        self._turn = t
        return t

    def get_turn(self) -> int:
        if self._redis_sync is None:
            return 0
        return int(self._redis_sync.get(self._turn_key) or 0)

    # --------------------------------------------------------------------------
    # Tool result persistence
    # --------------------------------------------------------------------------

    def store_tool_result(
        self,
        tool_name: str,
        raw_result: str,
        summary: str,
        metadata: Optional[Dict] = None,
    ) -> str:
        """Store tool result in ChromaDB, return chunk_id. Also cache summary in Redis."""
        chunk_id = f"{tool_name}_{uuid.uuid4().hex[:8]}"
        coll_name = f"agent_tool_results_{self.session_id}"
        ok = self._chroma.upsert(
            collection_name=coll_name,
            chunk_id=chunk_id,
            document=raw_result,
            metadata={
                "session_id": self.session_id,
                "tool_name": tool_name,
                "summary": summary[:500],
                "ts": _now(),
                "char_count": len(raw_result),
                **(metadata or {})
            },
        )
        if ok and self._redis_sync:
            # Cache short summary in Redis for fast access
            ref_key = f"collab:{self.session_id}:toolref:{chunk_id}"
            self._redis_sync.set(ref_key, summary[:TOOL_RESULT_SUMMARIZE_MAX], ex=7200)
        return chunk_id if ok else ""

    def get_tool_result_ref(self, chunk_id: str) -> Optional[str]:
        if self._redis_sync is None:
            return None
        ref_key = f"collab:{self.session_id}:toolref:{chunk_id}"
        return self._redis_sync.get(ref_key)

    # --------------------------------------------------------------------------
    # Compression checkpoint
    # --------------------------------------------------------------------------

    def save_checkpoint(
        self,
        role: str,
        messages: List[Dict],
        summary: str,
    ) -> None:
        checkpoint = {
            "role": role,
            "summary": summary,
            "ts": _now(),
            "turn": self._turn,
        }
        if self._redis_sync:
            self._redis_sync.set(
                self._checkpoint,
                json.dumps(checkpoint, ensure_ascii=False),
            )
        # Also persist to ChromaDB
        coll_name = f"agent_sessions_{self.session_id}"
        self._chroma.upsert(
            collection_name=coll_name,
            chunk_id=f"{role}_turn{self._turn}_{uuid.uuid4().hex[:6]}",
            document=summary,
            metadata={
                "session_id": self.session_id,
                "role": role,
                "turn": self._turn,
                "ts": _now(),
            },
        )

    def load_checkpoint(self) -> Optional[Dict]:
        if self._redis_sync is None:
            return None
        raw = self._redis_sync.get(self._checkpoint)
        if raw:
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                pass
        return None

    # --------------------------------------------------------------------------
    # Token budget monitoring
    # --------------------------------------------------------------------------

    def check_compress(self, messages: List[Dict]) -> bool:
        """Return True if context exceeds budget and needs compression."""
        total = sum(_estimate_tokens(json.dumps(m, ensure_ascii=False)) for m in messages)
        self._total_tokens = total
        return total > int(self.budget_tokens * self.compress_at_ratio)

    def get_total_tokens(self) -> int:
        return self._total_tokens

    def should_summarize_result(self, result: str) -> bool:
        return len(result) > self.summarize_threshold

    # --------------------------------------------------------------------------
    # Snapshot
    # --------------------------------------------------------------------------

    def snapshot(self) -> ContextSnapshot:
        return ContextSnapshot(
            session_id=self.session_id,
            ts=_now(),
            a_messages=self.load_context_a(),
            b_messages=self.load_context_b(),
            shared_kv=self.kv_get_all(),
            compression_checkpoint=self.load_checkpoint(),
            turn=self.get_turn(),
            state=self.get_state(),
        )

    # --------------------------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------------------------

    def close(self) -> None:
        """Delete all Redis keys for this session + disconnect."""
        logger.info(f"[ContextBus] Closing session {self.session_id}")
        if self._redis_sync:
            try:
                self._redis_sync.delete(*self._all_keys)
            except Exception as e:
                logger.warning(f"[ContextBus] cleanup error: {e}")
            try:
                self._redis_sync.close()
            except Exception:
                pass

    def cleanup_collections(self) -> None:
        """Delete ChromaDB collections for this session."""
        if _CHROMA_AVAILABLE:
            self._chroma.delete_collection(f"agent_tool_results_{self.session_id}")
            self._chroma.delete_collection(f"agent_sessions_{self.session_id}")

    # --------------------------------------------------------------------------
    # Session persistence (for checkpoint / resume)
    # --------------------------------------------------------------------------

    def save_session_state(self, path: str) -> None:
        """Save full session state to a JSON file for later resume."""
        snapshot = self.snapshot()
        with open(path, "w") as f:
            json.dump({
                "session_id": snapshot.session_id,
                "ts": snapshot.ts,
                "state": snapshot.state,
                "turn": snapshot.turn,
                "shared_kv": snapshot.shared_kv,
                "a_messages": snapshot.a_messages,
                "b_messages": snapshot.b_messages,
            }, f, ensure_ascii=False, indent=2)
        logger.info(f"[ContextBus] Session saved to {path}")

    @classmethod
    def load_session_state(cls, path: str) -> Optional[Dict]:
        """Load session state from a JSON file."""
        try:
            with open(path) as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"[ContextBus] load_session_state error: {e}")
            return None
