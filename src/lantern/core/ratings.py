"""Rating scale: normalisation, ordinal, bucket."""

from __future__ import annotations

from dataclasses import dataclass

from lantern.core.config import RatingsConfig


@dataclass(frozen=True)
class RatingScale:
    """Ordinal rating scale (0 = best) with buckets for the market factor."""

    scale: tuple[str, ...]
    buckets: tuple[str, ...]
    bucket_of: dict[str, int]
    aliases: dict[str, str]

    @classmethod
    def from_config(cls, cfg: RatingsConfig) -> RatingScale:
        bucket_names = tuple(cfg.buckets)
        bucket_of = {r: i for i, members in enumerate(cfg.buckets.values()) for r in members}
        aliases = {k.upper().replace(" ", ""): v for k, v in cfg.aliases.items()}
        return cls(tuple(cfg.scale), bucket_names, bucket_of, aliases)

    def normalise(self, raw: object) -> str | None:
        """Canonical rating for a raw label, or None if it is not on the scale.

        Agency prefixes ('CRISIL AA+', 'IND AA') and suffixes such as '(CE)' or '/Stable'
        are stripped after explicit aliases are tried.
        """
        if raw is None:
            return None
        text = str(raw).strip().upper().replace(" ", "")
        if text in self.aliases:
            return self.aliases[text]
        text = text.split("/")[0]
        for prefix in ("CRISIL", "ICRA", "CARE", "IND", "BWR", "ACUITE", "INDRA"):
            if text.startswith(prefix) and text[len(prefix) :] in self.scale:
                text = text[len(prefix) :]
                break
        if "(" in text:
            text = text.split("(")[0]
        return text if text in self.scale else None

    def ordinal(self, rating: str) -> int:
        return self.scale.index(rating)

    def bucket(self, rating: str) -> int:
        return self.bucket_of[rating]
