"""Creates the local test user. Run from backend/: .venv/bin/python seed.py

For local development only. The login comes from TEST_USERNAME, TEST_EMAIL and TEST_PASSWORD in .env.
"""

from sqlalchemy import select

from app.config import settings
from app.database import Base, SessionLocal, engine
from app.models import User
from app.security import hash_password


def main() -> None:
    if settings.cookie_secure:
        raise SystemExit("Refusing to create the test user: this looks like a live site.")
    if not (settings.test_username and settings.test_email and settings.test_password):
        raise SystemExit("Set TEST_USERNAME, TEST_EMAIL and TEST_PASSWORD in .env first.")

    Base.metadata.create_all(engine)
    email = settings.test_email.lower()  # the login page looks emails up in lower case
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == email))
        if user is None:
            user = User(username=settings.test_username, email=email)
            db.add(user)
        user.password_hash = hash_password(settings.test_password)
        db.commit()
    print("Test user is ready. The login details are in .env.")


if __name__ == "__main__":
    main()
