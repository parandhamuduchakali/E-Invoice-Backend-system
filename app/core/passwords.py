"""The password policy, in one place.

Applied wherever a password is set — registration, a manager creating a
member, a manager resetting one, self-service change, and the emailed reset —
so the rule cannot differ by route.

The policy is length plus a short denylist, not character-class rules. NIST
SP 800-63B is clear that composition rules ("one uppercase, one symbol") make
passwords predictably worse, and that the two checks that matter are minimum
length and rejecting passwords that are known to be common. The denylist here
is deliberately short: it catches the passwords an attacker tries *first*,
which is where nearly all of the protection lies. A breach-corpus check (Have I
Been Pwned's k-anonymity API) would be the next step and is an external call.
"""

from __future__ import annotations

import re

MIN_LENGTH = 10
MAX_LENGTH = 128

# The passwords an attacker's first hundred guesses are made of. Lower-case;
# candidates are compared after stripping digits/punctuation too, so
# "Password123!" is still "password".
_COMMON = frozenset(
    {
        "password", "passw0rd", "letmein", "welcome", "qwerty", "qwertyuiop", "abc123", "iloveyou",
        "monkey", "dragon", "sunshine", "princess", "football", "baseball", "shadow", "master",
        "superman", "batman", "trustno1", "admin", "administrator", "root", "changeme", "secret",
        "login", "hello", "freedom", "whatever", "starwars", "computer", "internet", "michael",
        "jennifer", "charlie", "einvoice", "invoice", "gstin", "india", "mumbai", "delhi", "bangalore",
        "123456", "12345678", "123456789", "1234567890", "111111", "000000", "1q2w3e4r", "zaq12wsx",
        "asdfgh", "zxcvbn", "qazwsx", "pass", "test", "guest", "user", "default",
    }
)

_STRIP_RE = re.compile(r"[^a-z]")


def validate_password(password: str, *, email: str | None = None) -> None:
    """Raises ``ValueError`` describing the first rule the password breaks.

    Args:
        password: The candidate, as typed.
        email: The account's address, when known — the local part is refused
            as a password because it is the first thing anyone would try.
    """
    if len(password) < MIN_LENGTH:
        raise ValueError(f"Password must be at least {MIN_LENGTH} characters.")
    if len(password) > MAX_LENGTH:
        raise ValueError(f"Password must be at most {MAX_LENGTH} characters.")
    if len(password.encode("utf-8")) > 72:
        raise ValueError("Password must be at most 72 UTF-8 bytes for bcrypt.")

    lowered = password.lower()
    core = _STRIP_RE.sub("", lowered)
    if lowered in _COMMON or core in _COMMON:
        raise ValueError("That password is among the most commonly used; choose something less guessable.")
    if len(set(lowered)) < 4:
        raise ValueError("Password uses too few distinct characters.")

    if email:
        local = email.split("@", 1)[0].lower()
        if len(local) >= 4 and local in lowered:
            raise ValueError("Password must not contain your email address.")
