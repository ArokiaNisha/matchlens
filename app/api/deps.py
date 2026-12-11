from __future__ import annotations

import uuid

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.db.models import CandidateProfile, User
from app.db.session import get_db
from app.errors import AppError
from app.logging import request_id_var
from app.services.profile import get_profile


def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    uid = request.session.get("uid")
    user = None
    if uid:
        try:
            user = db.get(User, uuid.UUID(uid))
        except ValueError:
            user = None
    if user is None:
        raise AppError(401, "not_authenticated", "Please sign in.")
    return user


def current_profile(user: User = Depends(current_user), db: Session = Depends(get_db)) -> CandidateProfile:
    p = get_profile(db, user)
    db.commit()
    return p


def require_admin(user: User = Depends(current_user)) -> User:
    if not user.is_admin:
        raise AppError(403, "forbidden", "Admins only.")
    return user


def request_id() -> str:
    return request_id_var.get()
