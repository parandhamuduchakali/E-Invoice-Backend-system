"""Authentication endpoints — registration and login.

Routes
------
POST /api/v1/auth/register   Create a new account.
POST /api/v1/auth/login      Authenticate and receive a JWT token.
GET  /api/v1/auth/me         Return the current authenticated user.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user
from app.database import get_db
from app.models.user import User
from app.schemas.user import TokenResponse, UserRegisterRequest, UserLoginRequest, UserResponse
from app.services import auth_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
async def register(
    payload: UserRegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """Create a new user account.

    Args:
        payload: Registration data (email, full_name, password).
        db: Injected database session.

    Returns:
        The newly created user profile.

    Raises:
        409 Conflict: When the email is already registered.
    """
    logger.info("Received registration request for '%s'.", payload.email)
    return await auth_service.register_user(db, payload)


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Authenticate and receive a JWT access token",
)
async def login(
    payload: UserLoginRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Authenticate with email and password.

    Args:
        payload: Login credentials (email, password).
        db: Injected database session.

    Returns:
        A JWT access token and its expiry information.

    Raises:
        401 Unauthorised: When credentials are invalid or account is inactive.
    """
    logger.info("Received login request for '%s'.", payload.email)
    return await auth_service.login_user(db, payload.email, payload.password)


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Return the currently authenticated user",
)
async def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the profile of the authenticated caller.

    Args:
        current_user: Resolved from the Bearer token by the dependency.

    Returns:
        The caller's user profile.

    Raises:
        401 Unauthorised: When the token is missing or invalid.
    """
    return UserResponse.model_validate(current_user)
