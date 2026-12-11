from __future__ import annotations

from sqlalchemy import Float
from sqlalchemy.dialects.postgresql import ARRAY

from app.config import settings


def embedding_type():
    """pgvector's Vector when available, otherwise a float[] column (same API for callers)."""
    if settings.vector_backend == "pgvector":
        from pgvector.sqlalchemy import Vector

        return Vector(settings.embedding_dim)
    return ARRAY(Float)
