from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import pipeline
from ..database import get_db
from ..models import Job, LoginSession, User
from ..schemas import DeleteAccountRequest, LoginRequest, RegisterRequest, UserResponse
from ..security import (
    CurrentUser,
    SessionToken,
    check_password,
    end_session,
    hash_password,
    start_session,
)
from ..storage import delete_kept_files, delete_user_files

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
    email = body.email.lower()
    user = db.scalar(select(User).where(User.email == email))
    if not check_password(db, f"login:{email}", body.password, user):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Email or password is incorrect.")
    start_session(db, user, response)
    return UserResponse.model_validate(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(response: Response, db: Db, token: SessionToken = None) -> None:
    end_session(db, token, response)


@router.get("/me")
def me(user: CurrentUser) -> UserResponse:
    return UserResponse.model_validate(user)


@router.post("/delete-account", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(
    body: DeleteAccountRequest, user: CurrentUser, response: Response, db: Db
) -> None:
    # Counted apart from login, so a stranger who blocks the login can't block this.
    if not check_password(db, f"account:{user.id}", body.password, user):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This password is incorrect.")
    user_id = user.id
    job_ids = db.scalars(select(Job.id).where(Job.owner_id == user_id)).all()
    delete_kept_files(user_id)  # First. If it fails, the account is still there to try again.
    # SQLite doesn't remove these by itself.
    db.execute(delete(Job).where(Job.owner_id == user_id))
    db.execute(delete(LoginSession).where(LoginSession.user_id == user_id))
    db.execute(delete(User).where(User.id == user_id))
    db.commit()
    for job_id in job_ids:
        pipeline.stop(job_id)
    delete_user_files(user_id)
    end_session(db, None, response)
