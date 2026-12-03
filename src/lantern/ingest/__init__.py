"""Ingestion: read CSV / Parquet / JSONL, normalise, validate, derive, quarantine."""

from lantern.ingest.adapters import IngestResult, load_market

__all__ = ["IngestResult", "load_market"]
