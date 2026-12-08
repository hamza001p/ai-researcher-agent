
import socket
from unittest.mock import patch

import pytest

from app.services.url_validator import is_safe_url


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost",
        "http://localhost:8000/admin",
        "http://127.0.0.1",
        "http://192.168.1.1",
        "http://10.0.0.1",
        "http://172.16.0.1",
        "http://169.254.169.254",
        "file:///etc/passwd",
        "ftp://example.com",
        "http://",
        "http://user:password@example.com",
    ],
)
def test_unsafe_urls_are_rejected(url):
    assert is_safe_url(url) is False


@patch("app.services.url_validator.socket.getaddrinfo")
def test_public_domain_is_allowed(mock_dns):
    mock_dns.return_value = [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            ("93.184.216.34", 80),
        )
    ]

    assert is_safe_url("https://example.com") is True


@patch("app.services.url_validator.socket.getaddrinfo")
def test_domain_resolving_to_private_ip_is_rejected(mock_dns):
    mock_dns.return_value = [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            ("192.168.1.10", 80),
        )
    ]

    assert is_safe_url("https://example.com") is False


@patch("app.services.url_validator.socket.getaddrinfo")
def test_domain_with_mixed_public_and_private_ips_is_rejected(mock_dns):
    mock_dns.return_value = [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            ("93.184.216.34", 80),
        ),
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            ("10.0.0.5", 80),
        ),
    ]

    assert is_safe_url("https://example.com") is False


@patch("app.services.url_validator.socket.getaddrinfo")
def test_dns_resolution_failure_is_rejected(mock_dns):
    mock_dns.side_effect = socket.gaierror(
        "DNS resolution failed"
    )

    assert is_safe_url("https://unknown-domain.example") is False


def test_public_ip_is_allowed():
    assert is_safe_url("https://93.184.216.34") is True
