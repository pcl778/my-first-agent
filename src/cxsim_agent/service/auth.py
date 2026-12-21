"""Local teaching keys only. In production set SERVICE__API_KEYS_JSON to e.g.
{"<private-key>":{"user":{"user_id":"u","tenant_id":"t","groups":["staff"]},"is_admin":false}}.
An explicit empty mapping disables all keys.
"""

import hmac
import json
import os
from dataclasses import dataclass

from pydantic import TypeAdapter

from ..schemas import UserIdentity


@dataclass(frozen=True)
class AuthPrincipal:
    user: UserIdentity
    is_admin: bool = False
    label: str = ""


class AuthRegistry:
    def __init__(self, keys: dict | str | None = None):
        if keys is None:
            keys = os.environ.get("SERVICE__API_KEYS_JSON")
        if keys is None:
            keys = {
                f"cxsim-{name}-key": AuthPrincipal(
                    UserIdentity(
                        user_id=role,
                        tenant_id="cxsim",
                        groups=("staff",) if role == "staff" else ("staff", role),
                    ),
                    is_admin=role == "admin",
                )
                for name, role in {
                    "staff": "staff",
                    "fab": "fab_eng",
                    "fae": "fae_sales",
                    "rd": "rd_core",
                    "exec": "exec",
                    "admin": "admin",
                }.items()
            }
        try:
            if isinstance(keys, str):
                keys = json.loads(keys)
            self._keys = TypeAdapter(dict[str, AuthPrincipal]).validate_python(keys)
        except ValueError:
            raise ValueError("Invalid SERVICE__API_KEYS_JSON") from None

    def resolve(self, api_key: str | None) -> AuthPrincipal | None:
        if not api_key:
            return None
        supplied = api_key.encode()
        result = None
        for key, principal in self._keys.items():
            if hmac.compare_digest(key.encode(), supplied):
                result = principal
        return result
