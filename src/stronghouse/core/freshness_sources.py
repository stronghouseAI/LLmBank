"""What the book check looks for, and the only web addresses it may ever open.

The list is code on purpose: a web page, a book or the model cannot add to it, and a
change goes through a pull request. Pure data. See docs/adr/0025-book-check.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

_LIFECYCLE_SITE = "https://endoflife.date"
_OWASP_RAW = "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets"
_OWASP_PAGES = "https://cheatsheetseries.owasp.org/cheatsheets"


@dataclass(frozen=True)
class Product:
    """Software whose support dates are published. `slug` is its name on endoflife.date."""

    slug: str
    label: str
    pattern: re.Pattern[str]  # group 1 is the version
    # Versions known by a name, e.g. Windows "XP", and the release they mean.
    names: dict[str, str] = field(default_factory=dict)

    @property
    def address(self) -> str:
        return f"{_LIFECYCLE_SITE}/api/v1/products/{self.slug}/"

    @property
    def page(self) -> str:
        return f"{_LIFECYCLE_SITE}/{self.slug}"


@dataclass(frozen=True)
class Topic:
    """Advice that has changed, and the one official page that says so."""

    key: str
    headline: str
    book_query: str  # finds the book's passages about it
    book_pattern: re.Pattern[str]  # a quote from the book must match this
    source_query: str
    # A quote from the page must match this, so that it says what changed.
    source_pattern: re.Pattern[str]
    address: str  # what shai downloads
    page: str  # what the person opens; usually the same


def _product(slug: str, label: str, words: str | None = None) -> Product:
    version = r"(?:\s+[Vv]ersion|\s+v\.?)?\s+v?(\d+(?:\.\d+)*)(?![\w%])"
    return Product(slug, label, re.compile(rf"\b{words or re.escape(label)}{version}"))


def _pattern(text: str) -> re.Pattern[str]:
    return re.compile(text, re.IGNORECASE)


PRODUCTS: tuple[Product, ...] = (
    _product("ubuntu", "Ubuntu"),
    _product("debian", "Debian", r"Debian(?:\s+GNU/Linux)?"),
    _product("fedora", "Fedora", r"Fedora(?:\s+Core)?"),
    _product("centos", "CentOS"),
    _product("freebsd", "FreeBSD"),
    _product("openbsd", "OpenBSD"),
    Product(
        "windows",
        "Windows",
        re.compile(r"\bWindows\s+(XP|Vista|7|8\.1|8)(?![\w.]*\w)"),
        {"XP": "5-sp3", "Vista": "6-sp2", "7": "7-sp1"},
    ),
    _product("macos", "Mac OS X", r"(?:Mac\s+)?OS\s+X"),
    _product("android", "Android"),
    _product("ios", "iOS"),
    _product("python", "Python"),
    _product("php", "PHP"),
    _product("ruby", "Ruby"),
    _product("rails", "Rails"),
    _product("perl", "Perl"),
    # Java is left out: its support dates differ by vendor, so one date would mislead.
    _product("qt", "Qt"),
    _product("mysql", "MySQL"),
    _product("postgresql", "PostgreSQL"),
)

TOPICS: tuple[Topic, ...] = (
    Topic(
        "password-hashing",
        "Storing passwords with fast hashes such as MD5 or SHA-1",
        "password hash md5 sha1 store",
        _pattern(r"md5|sha-?1\b|\bcrypt\b"),
        "password hashing algorithms md5 sha-1 argon2id less secure",
        _pattern(r"md5|sha-1"),
        f"{_OWASP_RAW}/Password_Storage_Cheat_Sheet.md",
        f"{_OWASP_PAGES}/Password_Storage_Cheat_Sheet.html",
    ),
    Topic(
        "old-tls",
        "Using SSL or early TLS versions",
        "ssl tls sslv3 sslv2 tlsv1 protocol version",
        _pattern(r"ssl\s?v?[23]|tls\s?v?1(?:\.[01])?(?![.\d])"),
        "tls 1.0 tls 1.1 deprecated sslv2 sslv3 disabled",
        _pattern(r"tls 1\.[01]|sslv[23]"),
        f"{_OWASP_RAW}/Transport_Layer_Security_Cheat_Sheet.md",
        f"{_OWASP_PAGES}/Transport_Layer_Security_Cheat_Sheet.html",
    ),
    Topic(
        "sha1",
        "Relying on the SHA-1 hash",
        "sha1 sha-1 hash digest signature",
        _pattern(r"sha-?1\b"),
        "sha-1 end of useful life phased out december 31 2030",
        _pattern(r"phased out|end of its useful life|retire|migrate"),
        "https://www.nist.gov/news-events/news/2022/12/nist-retires-sha-1-cryptographic-algorithm",
        "https://www.nist.gov/news-events/news/2022/12/nist-retires-sha-1-cryptographic-algorithm",
    ),
    Topic(
        "wifi-wep-wpa",
        "Protecting Wi-Fi with WEP or the first WPA",
        "wep wpa tkip wireless encryption access point",
        _pattern(r"\bwep\b|\bwpa\b|\btkip\b"),
        "wep wpa tkip replaced wpa2 wpa3",
        _pattern(r"replaced|vulnerab|limited protection|should not|only devices supporting"),
        "https://www.wi-fi.org/faq/what-are-legacy-protocols",
        "https://www.wi-fi.org/faq/what-are-legacy-protocols",
    ),
    Topic(
        "ssh-dsa",
        "Using DSA keys with SSH",
        "ssh dsa key ssh-keygen id_dsa ssh-dss",
        _pattern(r"\bdsa\b|ssh-dss|id_dsa"),
        "ssh-dss dsa public key algorithm weak disable",
        _pattern(r"weak|disable|recommend against"),
        "https://www.openssh.org/legacy.html",
        "https://www.openssh.org/legacy.html",
    ),
    Topic(
        "php-mysql",
        "Using PHP's old mysql_ functions",
        "mysql_query mysql_connect php mysql_real_escape_string",
        _pattern(r"mysql_\w+"),
        "extension deprecated php 5.5.0 removed php 7.0.0 mysqli pdo_mysql",
        _pattern(r"deprecated|removed"),
        "https://www.php.net/manual/extensions/book.mysql.php",
        "https://www.php.net/manual/extensions/book.mysql.php",
    ),
    Topic(
        "iptables",
        "Building a firewall with iptables",
        "iptables netfilter firewall rules chain",
        _pattern(r"iptables|ipchains"),
        "iptables being replaced by nftables",
        _pattern(r"nftables"),
        "https://www.debian.org/doc/manuals/debian-handbook/sect.firewall-packet-filtering.en.html",
        "https://www.debian.org/doc/manuals/debian-handbook/sect.firewall-packet-filtering.en.html",
    ),
    Topic(
        "truecrypt",
        "Encrypting disks with TrueCrypt",
        "truecrypt encrypted volume container",
        _pattern(r"truecrypt"),
        "using truecrypt is not secure unfixed security issues",
        _pattern(r"truecrypt"),
        "https://truecrypt.sourceforge.net/",
        "https://truecrypt.sourceforge.net/",
    ),
)

APPROVED_ADDRESSES: frozenset[str] = frozenset(
    [*(product.address for product in PRODUCTS), *(topic.address for topic in TOPICS)]
)


def approved_sites() -> list[tuple[str, str]]:
    """(site, what it is used for), for showing to the person."""
    uses: dict[str, list[str]] = {}
    for product in PRODUCTS:
        uses.setdefault(_site(product.address), []).append(product.label)
    for topic in TOPICS:
        uses.setdefault(_site(topic.address), []).append(topic.headline)
    return [(site, "; ".join(what)) for site, what in uses.items()]


def _site(address: str) -> str:
    return urlparse(address).netloc
