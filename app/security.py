import hashlib
import hmac
import re
import secrets

ITERATIONS = 240_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,32}$")


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode(), ITERATIONS).hex()
    return f"pbkdf2_sha256${ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iterations, salt, digest = stored.split("$")
    except ValueError:
        return False
    if algo != "pbkdf2_sha256":
        return False
    check = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode(), int(iterations)).hex()
    return hmac.compare_digest(check, digest)


def validate_credentials(username: str, password: str) -> str | None:
    """Возвращает текст ошибки или None, если логин и пароль допустимы."""
    if not USERNAME_RE.match(username):
        return "Логин: от 3 до 32 символов, латинские буквы, цифры и знак подчёркивания."
    if len(password) < 8:
        return "Пароль должен быть не короче 8 символов."
    if len(password) > 128:
        return "Пароль слишком длинный."
    return None
