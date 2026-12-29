"""Creates the local test user. Run from backend/: .venv/bin/python seed.py

For local development only: this password is in the code, so anyone can read it.
"""

from sqlalchemy import select

from app.config import settings
from app.database import Base, SessionLocal, engine
from app.models import User
from app.security import hash_password

TEST_USERNAME = "testuser"
TEST_EMAIL = "testuser@example.com"
TEST_PASSWORD = "evindra-test-2026"


def main() -> None:
    if settings.cookie_secure:
        raise SystemExit("Refusing to create the test user: this looks like a live site.")

    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == TEST_EMAIL))
        if user is None:
            user = User(username=TEST_USERNAME, email=TEST_EMAIL)
            db.add(user)
        user.password_hash = hash_password(TEST_PASSWORD)
        db.commit()
    print("Test user is ready. The login details are at the top of seed.py.")


if __name__ == "__main__":
    main()
