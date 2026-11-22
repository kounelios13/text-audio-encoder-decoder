"""Self-signed TLS certificate helper for LAN HTTPS microphone access."""

from datetime import datetime, timedelta, timezone
import ipaddress
from pathlib import Path
import socket

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


def get_lan_ip() -> str | None:
    """Return the host's primary LAN IPv4 address, or None if unavailable."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        return None
    finally:
        sock.close()
    return None


def ensure_self_signed_cert(
    cert_dir: str | Path,
    extra_ips: list[str] | None = None,
    force: bool = False,
) -> tuple[Path, Path]:
    """Ensure a self-signed TLS cert/key pair exists in `cert_dir`.

    Includes Subject Alternative Names for localhost, 127.0.0.1, ::1, the
    detected LAN IP (if any), and any `extra_ips`. Requires no external
    `openssl` binary (works identically on Linux and Windows 10/11).
    """
    out_dir = Path(cert_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_path = out_dir / "cert.pem"
    key_path = out_dir / "key.pem"

    if not force and cert_path.exists() and key_path.exists():
        return cert_path, key_path

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "acoustic-modem.local"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Acoustic Modem Local"),
        ]
    )

    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.DNSName("acoustic-modem.local"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
        x509.IPAddress(ipaddress.IPv6Address("::1")),
    ]

    candidate_ips = set(extra_ips or [])
    lan_ip = get_lan_ip()
    if lan_ip:
        candidate_ips.add(lan_ip)

    for raw_ip in sorted(candidate_ips):
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(raw_ip)))
        except ValueError:
            continue

    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName(san_entries),
            critical=False,
        )
        .sign(private_key, hashes.SHA256())
    )

    key_path.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path
