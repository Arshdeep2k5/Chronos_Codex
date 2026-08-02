"""Local telemetry adapters for optional third-party instrumentation."""

from __future__ import annotations

from chromadb.telemetry.product import ProductTelemetryClient, ProductTelemetryEvent
from overrides import override


class NoOpProductTelemetry(ProductTelemetryClient):
    """Disable optional Chroma product telemetry for Chronos's local-first CLI."""

    @override
    def capture(self, event: ProductTelemetryEvent) -> None:
        """Accept Chroma events without emitting network calls or console errors."""
        del event
