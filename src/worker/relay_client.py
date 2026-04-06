"""Relay client for NAT traversal (Phase 1).

Connects to relay servers operated in the cloud. The relay splices
TCP streams between two workers that cannot connect directly.
Workers authenticate with short-lived tokens provided by the Coordinator.

Phase 1 is relay-only; Phase 2 will add STUN hole-punching.
"""

from __future__ import annotations

import asyncio
import ssl
import time

import structlog

from worker.config import WorkerConfig

logger = structlog.get_logger(__name__)


class RelayConnection:
    """A single relay-mediated connection to a peer worker.

    Wraps an asyncio TCP connection through a relay server. The relay
    authenticates both ends with session tokens and then proxies bytes
    transparently. TLS terminates at each worker (relay sees ciphertext).
    """

    def __init__(
        self,
        relay_host: str,
        relay_port: int,
        relay_token: str,
        session_id: str,
        peer_node_id: str,
    ) -> None:
        self.relay_host = relay_host
        self.relay_port = relay_port
        self.relay_token = relay_token
        self.session_id = session_id
        self.peer_node_id = peer_node_id

        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._connected = False
        self._bytes_sent = 0
        self._bytes_received = 0
        self._connected_at: float = 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def stats(self) -> dict:
        return {
            "connected": self._connected,
            "bytes_sent": self._bytes_sent,
            "bytes_received": self._bytes_received,
            "uptime_s": time.monotonic() - self._connected_at if self._connected else 0,
        }

    async def connect(self, timeout: float = 30.0) -> None:
        """Connect to the relay server and authenticate.

        Protocol:
        1. Open TCP connection to relay_host:relay_port
        2. Send auth frame: "AUTH <session_id> <relay_token>\n"
        3. Wait for "OK\n" response
        4. Connection is now a transparent pipe to the peer
        """
        logger.info(
            "relay_connecting",
            relay=f"{self.relay_host}:{self.relay_port}",
            session_id=self.session_id,
            peer=self.peer_node_id,
        )

        try:
            # Create TLS context for relay connection
            ssl_ctx = ssl.create_default_context()
            # In production, use proper certs; for dev, allow self-signed
            ssl_ctx.check_hostname = True
            ssl_ctx.verify_mode = ssl.CERT_REQUIRED

            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_connection(
                    self.relay_host,
                    self.relay_port,
                    ssl=ssl_ctx,
                ),
                timeout=timeout,
            )

            # Send authentication frame
            auth_msg = f"AUTH {self.session_id} {self.relay_token}\n"
            self._writer.write(auth_msg.encode())
            await self._writer.drain()

            # Wait for OK response
            response = await asyncio.wait_for(
                self._reader.readline(),
                timeout=10.0,
            )
            response_str = response.decode().strip()
            if response_str != "OK":
                raise ConnectionError(f"Relay auth failed: {response_str}")

            self._connected = True
            self._connected_at = time.monotonic()
            logger.info(
                "relay_connected",
                relay=f"{self.relay_host}:{self.relay_port}",
                session_id=self.session_id,
            )

        except Exception:
            logger.error("relay_connect_failed", exc_info=True)
            await self.close()
            raise

    async def send(self, data: bytes) -> None:
        """Send data through the relay connection."""
        if not self._connected or self._writer is None:
            raise ConnectionError("Not connected to relay")

        # Frame the data: 4-byte big-endian length prefix + payload
        length = len(data)
        frame = length.to_bytes(4, "big") + data
        self._writer.write(frame)
        await self._writer.drain()
        self._bytes_sent += len(data)

    async def receive(self, timeout: float = 60.0) -> bytes:
        """Receive a framed message from the relay connection."""
        if not self._connected or self._reader is None:
            raise ConnectionError("Not connected to relay")

        # Read 4-byte length prefix
        length_bytes = await asyncio.wait_for(
            self._reader.readexactly(4),
            timeout=timeout,
        )
        length = int.from_bytes(length_bytes, "big")

        if length > 128 * 1024 * 1024:  # 128 MB sanity limit
            raise ValueError(f"Frame too large: {length} bytes")

        # Read payload
        data = await asyncio.wait_for(
            self._reader.readexactly(length),
            timeout=timeout,
        )
        self._bytes_received += len(data)
        return data

    async def close(self) -> None:
        """Close the relay connection."""
        self._connected = False
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:
                pass
            self._writer = None
        self._reader = None
        logger.info("relay_connection_closed", session_id=self.session_id)


class RelayManager:
    """Manages relay connections to multiple peers.

    The Coordinator provides relay configurations in the RegisterResponse
    and StartInferenceCommand messages.
    """

    def __init__(self, config: WorkerConfig) -> None:
        self._config = config
        self._connections: dict[str, RelayConnection] = {}  # peer_node_id -> connection

    @property
    def connections(self) -> dict[str, RelayConnection]:
        return dict(self._connections)

    async def connect_to_peer(
        self,
        relay_host: str,
        relay_port: int,
        relay_token: str,
        session_id: str,
        peer_node_id: str,
    ) -> RelayConnection:
        """Establish a relay connection to a peer worker.

        If a connection to this peer already exists, close it and reconnect.
        """
        # Close existing connection to this peer
        existing = self._connections.pop(peer_node_id, None)
        if existing is not None:
            await existing.close()

        conn = RelayConnection(
            relay_host=relay_host,
            relay_port=relay_port,
            relay_token=relay_token,
            session_id=session_id,
            peer_node_id=peer_node_id,
        )

        try:
            await conn.connect()
            self._connections[peer_node_id] = conn
            return conn
        except Exception:
            logger.error("peer_connect_failed", peer=peer_node_id, exc_info=True)
            raise

    def get_connection(self, peer_node_id: str) -> RelayConnection | None:
        """Get an active connection to a peer."""
        conn = self._connections.get(peer_node_id)
        if conn and conn.is_connected:
            return conn
        return None

    async def disconnect_peer(self, peer_node_id: str) -> None:
        """Disconnect from a specific peer."""
        conn = self._connections.pop(peer_node_id, None)
        if conn:
            await conn.close()

    async def close_all(self) -> None:
        """Close all relay connections."""
        for peer_id, conn in list(self._connections.items()):
            await conn.close()
        self._connections.clear()
        logger.info("all_relay_connections_closed")

    def active_peer_count(self) -> int:
        return sum(1 for c in self._connections.values() if c.is_connected)
