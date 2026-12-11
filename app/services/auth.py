from __future__ import annotations

import re

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import CandidateProfile, User
from app.errors import AppError

_ph = PasswordHasher()
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def register(db: Session, email: str, password: str) -> User:
    email = email.strip().lower()
    if not _EMAIL_RE.match(email):
        raise AppError(422, "invalid_email", "Enter a valid email address.")
    if len(password) < 8:
        raise AppError(422, "weak_password", "Password must be at least 8 characters.")
    if db.scalar(select(User).where(User.email == email)):
        raise AppError(409, "email_taken", "An account with this email already exists.")
    user = User(email=email, password_hash=_ph.hash(password), is_admin=email in settings.admin_email_set)
    db.add(user)
    db.flush()
    db.add(CandidateProfile(user_id=user.id))
    db.commit()
    return user


def authenticate(db: Session, email: str, password: str) -> User:
    user = db.scalar(select(User).where(User.email == email.strip().lower()))
    try:
        if not user:
            _ph.verify(_DUMMY_HASH, password)  # equalise timing for unknown emails
            raise VerifyMismatchError
        _ph.verify(user.password_hash, password)
    except VerifyMismatchError:
        raise AppError(401, "bad_credentials", "Incorrect email or password.") from None
    return user


_DUMMY_HASH = _ph.hash("not-a-real-password")
