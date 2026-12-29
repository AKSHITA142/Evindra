from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import User
from ..schemas import LoginRequest, RegisterRequest, UserResponse
from ..security import (
    CurrentUser,
    SessionToken,
    end_session,
    hash_password,
    password_matches,
    start_session,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])
Db = Annotated[Session, Depends(get_db)]


def taken(field: str, message: str) -> HTTPException:
    return HTTPException(status.HTTP_409_CONFLICT, {"field": field, "message": message})


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, response: Response, db: Db) -> UserResponse:
    email = body.email.lower()
    if db.scalar(select(User.id).where(User.email == email)):
        raise taken("email", "This email already has an account. Log in instead.")
    if db.scalar(select(User.id).where(func.lower(User.username) == body.username.lower())):
        raise taken("username", "This username is taken. Try another.")

    user = User(username=body.username, email=email, password_hash=hash_password(body.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # someone took it between the check and the save
        db.rollback()
        raise taken("email", "This email or username was just taken. Try another.") from None

    start_session(db, user, response)
    return UserResponse.model_validate(user)


@router.post("/login")
def login(body: LoginRequest, response: Response, db: Db) -> UserResponse:
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if not password_matches(body.password, user):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Email or password is incorrect.")
    start_session(db, user, response)
    return UserResponse.model_validate(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(response: Response, db: Db, token: SessionToken = None) -> None:
    end_session(db, token, response)


@router.get("/me")
def me(user: CurrentUser) -> UserResponse:
    return UserResponse.model_validate(user)
