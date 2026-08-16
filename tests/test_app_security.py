from __future__ import annotations

from app import _is_local_bind_address


def test_only_loopback_bind_addresses_are_treated_as_local() -> None:
    assert _is_local_bind_address("127.0.0.1") is True
    assert _is_local_bind_address("::1") is True
    assert _is_local_bind_address("localhost") is True
    assert _is_local_bind_address("0.0.0.0") is False
    assert _is_local_bind_address("192.168.1.20") is False
