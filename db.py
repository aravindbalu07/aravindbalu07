from __future__ import annotations

import os
from dataclasses import dataclass

from passlib.context import CryptContext
from sqlalchemy import Boolean, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

DB_PATH = "sqlite:///app.db"
PWD_CONTEXT = CryptContext(schemes=["bcrypt"], deprecated="auto")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)


@dataclass
class AuthUser:
    id: int
    email: str
    is_admin: bool


engine = create_engine(DB_PATH, future=True)


def init_db() -> None:
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        _seed_user(
            session,
            email=os.getenv("DEFAULT_ADMIN_EMAIL", "admin@example.com"),
            password=os.getenv("DEFAULT_ADMIN_PASSWORD", "admin123"),
            is_admin=True,
        )
        _seed_user(
            session,
            email=os.getenv("DEFAULT_USER_EMAIL", "user@example.com"),
            password=os.getenv("DEFAULT_USER_PASSWORD", "user123"),
            is_admin=False,
        )
        session.commit()


def _seed_user(session: Session, email: str, password: str, is_admin: bool) -> None:
    existing = session.scalar(select(User).where(User.email == email))
    if existing:
        return
    session.add(
        User(email=email, password_hash=PWD_CONTEXT.hash(password), is_admin=is_admin)
    )


def authenticate(email: str, password: str) -> AuthUser | None:
    with Session(engine) as session:
        user = session.scalar(select(User).where(User.email == email))
        if user and PWD_CONTEXT.verify(password, user.password_hash):
            return AuthUser(id=user.id, email=user.email, is_admin=user.is_admin)
    return None
