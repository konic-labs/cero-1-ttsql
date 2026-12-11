"""Sample databases for the playground: synthetic data made by code with a fixed seed.

Nothing here is copied from a benchmark, a training set or a customer. Each build gives the same rows.
"""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

FIRST_NAMES = (
    "Ahmet, Mehmet, Ayşe, Fatma, Emre, Zeynep, Can, Elif, Burak, Selin, Murat, Deniz, Gizem, Oğuz, "
    "Ece, Serkan, Hande, Kerem, Büşra, Tolga, İrem, Onur, Merve, Çağrı"
).split(", ")
LAST_NAMES = (
    "Yılmaz, Kaya, Demir, Şahin, Çelik, Yıldız, Aydın, Öztürk, Arslan, Doğan, Kılıç, Aslan, Çetin, "
    "Koç, Kurt, Özdemir, Polat, Erdoğan, Güneş, Bulut"
).split(", ")
CITIES = (
    "İstanbul, Ankara, İzmir, Bursa, Antalya, Konya, Adana, Gaziantep, Kayseri, Eskişehir, Trabzon, "
    "Samsun, Denizli, Mersin"
).split(", ")


@dataclass(frozen=True)
class Sample:
    """One sample database: its file name, how it is shown, and questions to try on it."""

    key: str
    title: str
    about: str
    questions: tuple[str, ...]
    build: Callable[[Path], None]


def _day(rng: random.Random, a: date, b: date) -> date:
    return a + timedelta(days=rng.randint(0, (b - a).days))


def _moment(rng: random.Random, a: date, b: date) -> str:
    d = _day(rng, a, b)
    return datetime(d.year, d.month, d.day, rng.randint(7, 22), rng.randint(0, 59), rng.randint(0, 59)).isoformat(" ")


def _ascii(s: str) -> str:
    return s.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")).lower()


def _write(path: Path, ddl: str, rows: dict[str, list[tuple]]) -> None:
    con = sqlite3.connect(path)
    try:
        con.executescript(ddl)
        for table, data in rows.items():
            if data:
                con.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(data[0]))})", data)
        con.commit()
    finally:
        con.close()


# A Turkish online shop: Turkish table and column names, 2024 to 2026.
MAGAZA_DDL = """
CREATE TABLE musteriler (
  musteri_id INTEGER PRIMARY KEY,
  ad TEXT NOT NULL,
  soyad TEXT NOT NULL,
  eposta TEXT UNIQUE,
  sehir TEXT,
  segment TEXT CHECK (segment IN ('bireysel', 'kurumsal')),
  kayit_tarihi DATE NOT NULL
);

CREATE TABLE kategoriler (
  kategori_id INTEGER PRIMARY KEY,
  kategori_adi TEXT NOT NULL,
  ust_kategori_id INTEGER REFERENCES kategoriler (kategori_id)
);

CREATE TABLE urunler (
  urun_id INTEGER PRIMARY KEY,
  urun_adi TEXT NOT NULL,
  kategori_id INTEGER NOT NULL REFERENCES kategoriler (kategori_id),
  birim_fiyat REAL NOT NULL,
  stok_adedi INTEGER NOT NULL DEFAULT 0,
  aktif_mi INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE siparisler (
  siparis_id INTEGER PRIMARY KEY,
  musteri_id INTEGER NOT NULL REFERENCES musteriler (musteri_id),
  siparis_tarihi DATE NOT NULL,
  durum TEXT CHECK (durum IN ('hazirlaniyor', 'kargoda', 'teslim_edildi', 'iptal')),
  odeme_yontemi TEXT CHECK (odeme_yontemi IN ('kredi_karti', 'havale', 'kapida_odeme')),
  kargo_ucreti REAL NOT NULL DEFAULT 0
);

CREATE TABLE siparis_kalemleri (
  kalem_id INTEGER PRIMARY KEY,
  siparis_id INTEGER NOT NULL REFERENCES siparisler (siparis_id),
  urun_id INTEGER NOT NULL REFERENCES urunler (urun_id),
  adet INTEGER NOT NULL,
  birim_fiyat REAL NOT NULL,
  indirim_orani REAL NOT NULL DEFAULT 0
);

CREATE TABLE iadeler (
  iade_id INTEGER PRIMARY KEY,
  kalem_id INTEGER NOT NULL REFERENCES siparis_kalemleri (kalem_id),
  iade_tarihi DATE NOT NULL,
  sebep TEXT,
  tutar REAL NOT NULL
);
""".strip()


def build_magaza(path: Path) -> None:
    rng = random.Random(20261210)
    kategoriler = [
        (1, "Elektronik", None),
        (2, "Ev ve Yaşam", None),
        (3, "Moda", None),
        (4, "Telefon", 1),
        (5, "Bilgisayar", 1),
        (6, "Küçük Ev Aletleri", 2),
        (7, "Mutfak", 2),
        (8, "Kadın Giyim", 3),
        (9, "Erkek Giyim", 3),
        (10, "Ayakkabı", 3),
    ]
    names = {
        4: ["Akıllı Telefon", "Telefon Kılıfı", "Şarj Aleti", "Kablosuz Kulaklık"],
        5: ["Dizüstü Bilgisayar", "Mekanik Klavye", "Kablosuz Mouse", "27 inç Monitör"],
        6: ["Robot Süpürge", "Kahve Makinesi", "Tost Makinesi", "Su Isıtıcı"],
        7: ["Çelik Tencere Seti", "Döküm Tava", "Bıçak Seti", "Porselen Tabak Seti"],
        8: ["Triko Kazak", "Keten Elbise", "Kot Ceket", "İpek Eşarp"],
        9: ["Oxford Gömlek", "Chino Pantolon", "Mont", "Polo Tişört"],
        10: ["Spor Ayakkabı", "Deri Bot", "Sandalet", "Koşu Ayakkabısı"],
    }
    price = {4: 9000, 5: 6000, 6: 2500, 7: 1200, 8: 900, 9: 1100, 10: 1800}
    urunler: list[tuple] = []
    for kat, lst in names.items():
        for name in lst:
            for variant in ("", " Pro", " Lite"):
                urunler.append(
                    (
                        len(urunler) + 1,
                        name + variant,
                        kat,
                        round(price[kat] * rng.uniform(0.2, 2.2), 2),
                        rng.randint(0, 400),
                        0 if rng.random() < 0.08 else 1,
                    )
                )
    musteriler = []
    for i in range(1, 401):
        ad, soyad = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        musteriler.append(
            (
                i,
                ad,
                soyad,
                f"{_ascii(ad)}.{_ascii(soyad)}{i}@ornek.com.tr",
                rng.choice(CITIES),
                "kurumsal" if rng.random() < 0.15 else "bireysel",
                _day(rng, date(2023, 1, 1), date(2026, 10, 1)).isoformat(),
            )
        )
    siparisler, kalemler, iadeler = [], [], []
    for sid in range(1, 3001):
        m = rng.choice(musteriler)
        when = _day(rng, max(date.fromisoformat(m[6]), date(2024, 1, 1)), date(2026, 11, 30))
        durum = rng.choices(["teslim_edildi", "kargoda", "hazirlaniyor", "iptal"], [80, 6, 4, 10])[0]
        if when < date(2026, 11, 20) and durum in ("kargoda", "hazirlaniyor"):
            durum = "teslim_edildi"
        siparisler.append(
            (
                sid,
                m[0],
                when.isoformat(),
                durum,
                rng.choices(["kredi_karti", "havale", "kapida_odeme"], [70, 18, 12])[0],
                0.0 if rng.random() < 0.4 else rng.choice([29.9, 39.9, 49.9]),
            )
        )
        for _ in range(rng.choices([1, 2, 3, 4], [50, 30, 15, 5])[0]):
            u = rng.choice(urunler)
            indirim = rng.choice([0, 0, 0, 0.05, 0.1, 0.15, 0.2])
            kalem_id = len(kalemler) + 1
            kalemler.append((kalem_id, sid, u[0], rng.choices([1, 2, 3], [80, 15, 5])[0], u[3], indirim))
            if durum == "teslim_edildi" and rng.random() < 0.05:
                iadeler.append(
                    (
                        len(iadeler) + 1,
                        kalem_id,
                        (when + timedelta(days=rng.randint(3, 20))).isoformat(),
                        rng.choice(["Beden uymadı", "Hasarlı ürün", "Vazgeçtim", "Yanlış ürün gönderildi", None]),
                        round(u[3] * (1 - indirim), 2),
                    )
                )
    _write(
        path,
        MAGAZA_DDL,
        {
            "musteriler": musteriler,
            "kategoriler": kategoriler,
            "urunler": urunler,
            "siparisler": siparisler,
            "siparis_kalemleri": kalemler,
            "iadeler": iadeler,
        },
    )


# A retail bank: branches, customers, accounts, cards, transactions and fraud alerts, in English.
BANK_DDL = """
CREATE TABLE branches (
  branch_id INTEGER PRIMARY KEY,
  branch_name TEXT NOT NULL,
  city TEXT NOT NULL,
  region TEXT NOT NULL,
  opened_on DATE
);

CREATE TABLE customers (
  customer_id INTEGER PRIMARY KEY,
  full_name TEXT NOT NULL,
  birth_date DATE,
  home_branch_id INTEGER REFERENCES branches (branch_id),
  segment TEXT NOT NULL CHECK (segment IN ('retail', 'premium', 'sme')),
  created_at TIMESTAMP NOT NULL
);

CREATE TABLE accounts (
  account_id INTEGER PRIMARY KEY,
  customer_id INTEGER NOT NULL REFERENCES customers (customer_id),
  iban TEXT UNIQUE NOT NULL,
  currency TEXT NOT NULL DEFAULT 'TRY',
  product TEXT NOT NULL CHECK (product IN ('current', 'savings', 'credit_line')),
  opened_at TIMESTAMP NOT NULL,
  closed_at TIMESTAMP,
  balance REAL NOT NULL DEFAULT 0
);

CREATE TABLE cards (
  card_id INTEGER PRIMARY KEY,
  account_id INTEGER NOT NULL REFERENCES accounts (account_id),
  card_kind TEXT NOT NULL CHECK (card_kind IN ('debit', 'credit', 'virtual')),
  issued_at TIMESTAMP NOT NULL,
  expires_on DATE NOT NULL,
  is_blocked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE transactions (
  txn_id INTEGER PRIMARY KEY,
  account_id INTEGER NOT NULL REFERENCES accounts (account_id),
  card_id INTEGER REFERENCES cards (card_id),
  txn_type TEXT NOT NULL CHECK (txn_type IN ('card_purchase', 'transfer_in', 'transfer_out', 'atm_withdrawal', 'fee', 'interest')),
  amount REAL NOT NULL, -- negative when money leaves the account
  merchant_name TEXT,
  channel TEXT CHECK (channel IN ('mobile', 'web', 'branch', 'pos', 'atm')),
  booked_at TIMESTAMP NOT NULL
);

CREATE TABLE alerts (
  alert_id INTEGER PRIMARY KEY,
  txn_id INTEGER NOT NULL REFERENCES transactions (txn_id),
  rule_code TEXT NOT NULL,
  score REAL NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('open', 'false_positive', 'confirmed_fraud')),
  raised_at TIMESTAMP NOT NULL,
  closed_at TIMESTAMP
);
""".strip()


def build_bank(path: Path) -> None:
    rng = random.Random(20261211)
    regions = {
        "İstanbul": "Marmara",
        "Bursa": "Marmara",
        "Ankara": "Central Anatolia",
        "Konya": "Central Anatolia",
        "Kayseri": "Central Anatolia",
        "Eskişehir": "Central Anatolia",
        "İzmir": "Aegean",
        "Denizli": "Aegean",
        "Antalya": "Mediterranean",
        "Adana": "Mediterranean",
        "Mersin": "Mediterranean",
        "Gaziantep": "Southeastern Anatolia",
        "Trabzon": "Black Sea",
        "Samsun": "Black Sea",
    }
    branches = []
    for city, region in regions.items():
        for suffix in ("Merkez", "Çarşı") if city in ("İstanbul", "Ankara", "İzmir") else ("Merkez",):
            branches.append(
                (
                    len(branches) + 1,
                    f"{city} {suffix}",
                    city,
                    region,
                    _day(rng, date(2005, 1, 1), date(2022, 12, 31)).isoformat(),
                )
            )
    customers = []
    for i in range(1, 601):
        customers.append(
            (
                i,
                f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
                _day(rng, date(1950, 1, 1), date(2004, 12, 31)).isoformat(),
                rng.choice(branches)[0],
                rng.choices(["retail", "premium", "sme"], [75, 15, 10])[0],
                _moment(rng, date(2015, 1, 1), date(2025, 12, 31)),
            )
        )
    accounts = []
    for c in customers:
        for product in ["current"] + rng.sample(["savings", "credit_line"], rng.randint(0, 2)):
            aid = len(accounts) + 1
            opened = _moment(rng, date.fromisoformat(c[5][:10]), date(2026, 6, 30))
            closed = _moment(rng, date(2026, 7, 1), date(2026, 11, 30)) if rng.random() < 0.04 else None
            accounts.append(
                (
                    aid,
                    c[0],
                    f"TR{rng.randint(10, 99)}0006{aid:018d}",
                    "TRY",
                    product,
                    opened,
                    closed,
                    round(rng.uniform(-20000, 0) if product == "credit_line" else rng.uniform(0, 250000), 2),
                )
            )
    cards = []
    for a in accounts:
        if a[4] == "savings":
            continue
        kind = rng.choice(["debit", "virtual"]) if a[4] == "current" else "credit"
        issued = _day(rng, date.fromisoformat(a[5][:10]), date(2026, 9, 30))
        cards.append(
            (
                len(cards) + 1,
                a[0],
                kind,
                issued.isoformat() + " 09:00:00",
                date(issued.year + 4, issued.month, 1).isoformat(),
                1 if rng.random() < 0.06 else 0,
            )
        )
    # Invented shop names, so no real company appears next to a fraud alert.
    merchants = (
        "Köşe Market, Mahalle Fırını, Yeşil Manav, Liman Akaryakıt, Kıyı Kahve, Ada Kitabevi, Pera Elektronik, "
        "Atlas Ev Eşyası, Çınar Eczanesi, Bulut Online, Rota Seyahat, Kule Spor, Papatya Çiçekçilik, Vadi Otopark"
    ).split(", ")
    card_of = {}
    for card in cards:
        card_of.setdefault(card[1], card[0])
    transactions, alerts = [], []
    for tid in range(1, 8001):
        a = rng.choice(accounts)
        kind = rng.choices(
            ["card_purchase", "transfer_in", "transfer_out", "atm_withdrawal", "fee", "interest"],
            [50, 15, 15, 10, 5, 5],
        )[0]
        card_id = card_of.get(a[0]) if kind in ("card_purchase", "atm_withdrawal") else None
        if kind in ("card_purchase", "atm_withdrawal") and card_id is None:
            kind = "transfer_out"
        amount = {
            "card_purchase": rng.uniform(20, 6000),
            "transfer_in": rng.uniform(500, 60000),
            "transfer_out": rng.uniform(100, 40000),
            "atm_withdrawal": rng.choice([200, 500, 1000, 2000, 5000]),
            "fee": rng.choice([9.9, 14.9, 29.9]),
            "interest": rng.uniform(5, 3000),
        }[kind]
        sign = 1 if kind in ("transfer_in", "interest") else -1
        channel = {"card_purchase": "pos", "atm_withdrawal": "atm", "fee": None, "interest": None}.get(
            kind, rng.choices(["mobile", "web", "branch"], [70, 22, 8])[0]
        )
        booked = _moment(rng, date(2024, 1, 1), date(2026, 11, 30))
        transactions.append(
            (
                tid,
                a[0],
                card_id,
                kind,
                round(sign * amount, 2),
                rng.choice(merchants) if kind == "card_purchase" else None,
                channel,
                booked,
            )
        )
        if kind in ("card_purchase", "transfer_out") and rng.random() < 0.03:
            status = rng.choices(["open", "false_positive", "confirmed_fraud"], [20, 60, 20])[0]
            raised = datetime.fromisoformat(booked) + timedelta(minutes=rng.randint(1, 90))
            closed = None if status == "open" else (raised + timedelta(hours=rng.randint(1, 120))).isoformat(" ")
            alerts.append(
                (
                    len(alerts) + 1,
                    tid,
                    rng.choice(["VEL-01", "GEO-02", "AMT-03", "NEW-04"]),
                    round(rng.uniform(40, 99), 2),
                    status,
                    raised.isoformat(" "),
                    closed,
                )
            )
    _write(
        path,
        BANK_DDL,
        {
            "branches": branches,
            "customers": customers,
            "accounts": accounts,
            "cards": cards,
            "transactions": transactions,
            "alerts": alerts,
        },
    )


# A mobile operator: tariffs, subscribers, calls, data sessions and payments, in English.
TELCO_DDL = """
CREATE TABLE tariffs (
  tariff_id INTEGER PRIMARY KEY,
  tariff_name TEXT NOT NULL,
  monthly_fee REAL NOT NULL,
  data_quota_gb INTEGER NOT NULL,
  voice_quota_min INTEGER NOT NULL
);

CREATE TABLE subscribers (
  subscriber_id INTEGER PRIMARY KEY,
  msisdn TEXT UNIQUE NOT NULL,
  tariff_id INTEGER NOT NULL REFERENCES tariffs (tariff_id),
  activation_date DATE NOT NULL,
  churn_date DATE,
  city TEXT,
  is_postpaid INTEGER NOT NULL
);

CREATE TABLE calls (
  call_id INTEGER PRIMARY KEY,
  caller_id INTEGER NOT NULL REFERENCES subscribers (subscriber_id),
  callee_msisdn TEXT NOT NULL,
  start_ts TIMESTAMP NOT NULL,
  duration_sec INTEGER NOT NULL,
  call_type TEXT CHECK (call_type IN ('voice', 'video')),
  cell_id TEXT
);

CREATE TABLE data_sessions (
  session_id INTEGER PRIMARY KEY,
  subscriber_id INTEGER NOT NULL REFERENCES subscribers (subscriber_id),
  start_ts TIMESTAMP NOT NULL,
  end_ts TIMESTAMP NOT NULL,
  mb_up REAL NOT NULL,
  mb_down REAL NOT NULL,
  rat TEXT CHECK (rat IN ('4G', '4.5G', '5G'))
);

CREATE TABLE payments (
  payment_id INTEGER PRIMARY KEY,
  subscriber_id INTEGER NOT NULL REFERENCES subscribers (subscriber_id),
  paid_at TIMESTAMP NOT NULL,
  amount REAL NOT NULL,
  channel TEXT CHECK (channel IN ('app', 'web', 'store', 'auto_pay'))
);
""".strip()


def build_telco(path: Path) -> None:
    rng = random.Random(20261212)
    tariffs = [
        (1, "Mini 5", 199.0, 5, 250),
        (2, "Smart 15", 329.0, 15, 750),
        (3, "Smart 30", 449.0, 30, 1000),
        (4, "Max 60", 649.0, 60, 2000),
        (5, "Unlimited Pro", 899.0, 200, 5000),
        (6, "Genç 20", 279.0, 20, 500),
    ]
    subscribers = []
    for i in range(1, 801):
        act = _day(rng, date(2019, 1, 1), date(2026, 8, 31))
        churn = _day(rng, max(act, date(2025, 1, 1)), date(2026, 11, 30)) if rng.random() < 0.12 else None
        subscribers.append(
            (
                i,
                f"90532{rng.randint(1000000, 9999999)}",
                rng.choice(tariffs)[0],
                act.isoformat(),
                churn.isoformat() if churn else None,
                rng.choice(CITIES),
                1 if rng.random() < 0.55 else 0,
            )
        )
    active = [s for s in subscribers if s[4] is None]
    calls, sessions, payments = [], [], []
    for cid in range(1, 6001):
        s = rng.choice(active)
        calls.append(
            (
                cid,
                s[0],
                f"90{rng.choice(['530', '532', '542', '555'])}{rng.randint(1000000, 9999999)}",
                _moment(rng, date(2026, 9, 1), date(2026, 11, 30)),
                int(rng.expovariate(1 / 180)) + 1,
                "video" if rng.random() < 0.07 else "voice",
                f"CELL-{rng.randint(1, 120):03d}",
            )
        )
    for sid in range(1, 6001):
        s = rng.choice(active)
        start = datetime.fromisoformat(_moment(rng, date(2026, 9, 1), date(2026, 11, 30)))
        end = start + timedelta(seconds=rng.randint(30, 5400))
        rat = rng.choices(["4G", "4.5G", "5G"], [35, 40, 25])[0]
        down = rng.expovariate(1 / (900 if rat == "5G" else 350))
        sessions.append(
            (
                sid,
                s[0],
                start.isoformat(" "),
                end.isoformat(" "),
                round(down * rng.uniform(0.05, 0.2), 2),
                round(down, 2),
                rat,
            )
        )
    fee = {t[0]: t[2] for t in tariffs}
    for s in subscribers:
        if not s[6]:
            continue
        for month in range(1, 12):
            if rng.random() < 0.07:
                continue
            day = date(2026, month, rng.randint(1, 28))
            if s[4] and day > date.fromisoformat(s[4]):
                break
            if day < date.fromisoformat(s[3]):
                continue
            payments.append(
                (
                    len(payments) + 1,
                    s[0],
                    f"{day.isoformat()} {rng.randint(8, 22):02d}:00:00",
                    fee[s[2]],
                    rng.choices(["app", "web", "store", "auto_pay"], [40, 15, 10, 35])[0],
                )
            )
    _write(
        path,
        TELCO_DDL,
        {
            "tariffs": tariffs,
            "subscribers": subscribers,
            "calls": calls,
            "data_sessions": sessions,
            "payments": payments,
        },
    )


SAMPLES: tuple[Sample, ...] = (
    Sample(
        key="magaza",
        title="Mağaza",
        about="A Turkish online shop, with Turkish table and column names",
        questions=(
            "2025 yılında kaç sipariş teslim edildi?",
            "İptal edilmemiş siparişlerde en çok ciro yapan 5 ürün hangisi? Ciro adet çarpı birim fiyattır.",
            "For each category, what share of its order items were returned? Show the highest first.",
            "Which courier company delivered the most orders in 2025?",
        ),
        build=build_magaza,
    ),
    Sample(
        key="bank",
        title="Bank",
        about="A retail bank: branches, customers, accounts, cards, transactions and fraud alerts",
        questions=(
            "Total card purchase amount for each month of 2026 and each card kind.",
            "For each region, how many premium customers have at least one blocked card?",
            "Hangi kural kodu en çok doğrulanmış dolandırıcılık uyarısı üretti?",
            "KOBİ müşterilerinin ortalama kredi notu nedir?",
        ),
        build=build_bank,
    ),
    Sample(
        key="telco",
        title="Telecom",
        about="A mobile operator: tariffs, subscribers, calls, data sessions and payments",
        questions=(
            "Which 10 subscribers downloaded the most data over 5G in November 2026?",
            "Average call length in minutes for each tariff.",
            "Her tarifede 2026 yılında kaç abone ayrıldı?",
            "Which cell has the most dropped calls?",
        ),
        build=build_telco,
    ),
)


def build_samples(dest: Path) -> dict[str, Path]:
    """Build every sample database into dest, replacing old copies. Returns each sample's file path by key."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = {}
    for sample in SAMPLES:
        path = dest / f"{sample.key}.db"
        path.unlink(missing_ok=True)
        sample.build(path)
        paths[sample.key] = path
    return paths
