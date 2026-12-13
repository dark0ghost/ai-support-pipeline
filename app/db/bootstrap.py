from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.security import hash_password
from app.models import ROLE_ADMIN
from app.repositories import UserRepository


async def ensure_primary_admin(
    session: AsyncSession,
    email: str | None = None,
    password: str | None = None,
) -> bool:
    """Create the initial admin on an empty users table (design decision 10).

    Returns True when the admin was created. If any user already exists,
    nothing is created and no existing data changes.
    """
    email = email if email is not None else settings.admin.email
    password = password if password is not None else settings.admin.password
    if not email or not password:
        return False

    users = UserRepository(session)
    _, total = await users.list(limit=1)
    if total > 0:
        return False

    await users.create(email=email, password_hash=hash_password(password), role=ROLE_ADMIN)
    await session.commit()
    return True
