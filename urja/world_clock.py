"""Offline, zero-dependency, DST-aware world clock for major cities & timezones.

Uses pure Python stdlib ``datetime`` (no ``tzdata`` package required on Windows)
so queries like "what time is it in New York" are answered deterministically from
the system UTC clock without falling through to an LLM.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ZoneSpec:
    display: str          # Human-friendly place name ("New York")
    std_offset_min: int   # Standard UTC offset in minutes (e.g. -300 for EST)
    dst_rule: str         # "none" | "us" | "eu" | "au" | "nz"
    std_name: str         # e.g. "Eastern Standard Time"
    dst_name: str = ""    # e.g. "Eastern Daylight Time"


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> datetime.date:
    """Return the nth (1-based) occurrence of weekday (Mon=0..Sun=6) in year/month."""
    first = datetime.date(year, month, 1)
    delta = (weekday - first.weekday()) % 7
    return first + datetime.timedelta(days=delta + 7 * (nth - 1))


def _last_weekday(year: int, month: int, weekday: int) -> datetime.date:
    """Return the last occurrence of weekday (Mon=0..Sun=6) in year/month."""
    if month == 12:
        nxt = datetime.date(year + 1, 1, 1)
    else:
        nxt = datetime.date(year, month + 1, 1)
    last = nxt - datetime.timedelta(days=1)
    delta = (last.weekday() - weekday) % 7
    return last - datetime.timedelta(days=delta)


def _is_dst(utc_dt: datetime.datetime, spec: ZoneSpec) -> bool:
    """Determine whether Daylight Saving Time is active at utc_dt for spec."""
    rule = spec.dst_rule
    if rule == "none":
        return False
    y = utc_dt.year
    std_delta = datetime.timedelta(minutes=spec.std_offset_min)

    if rule == "us":
        # US / Canada: 2nd Sunday of March 02:00 standard -> 1st Sunday of Nov 02:00 daylight (01:00 standard)
        start_std = datetime.datetime.combine(_nth_weekday(y, 3, 6, 2), datetime.time(2, 0))
        end_std = datetime.datetime.combine(_nth_weekday(y, 11, 6, 1), datetime.time(1, 0))
        start_utc = (start_std - std_delta).replace(tzinfo=datetime.timezone.utc)
        end_utc = (end_std - std_delta).replace(tzinfo=datetime.timezone.utc)
        return start_utc <= utc_dt < end_utc

    if rule == "eu":
        # UK / EU: last Sunday of March 01:00 UTC -> last Sunday of October 01:00 UTC
        start_utc = datetime.datetime.combine(
            _last_weekday(y, 3, 6), datetime.time(1, 0), tzinfo=datetime.timezone.utc
        )
        end_utc = datetime.datetime.combine(
            _last_weekday(y, 10, 6), datetime.time(1, 0), tzinfo=datetime.timezone.utc
        )
        return start_utc <= utc_dt < end_utc

    if rule == "au":
        # Australia (NSW/VIC/SA/TAS/ACT): 1st Sun Oct 02:00 std -> 1st Sun Apr 02:00 std (03:00 DST)
        end_std = datetime.datetime.combine(_nth_weekday(y, 4, 6, 1), datetime.time(2, 0))
        start_std = datetime.datetime.combine(_nth_weekday(y, 10, 6, 1), datetime.time(2, 0))
        end_utc = (end_std - std_delta).replace(tzinfo=datetime.timezone.utc)
        start_utc = (start_std - std_delta).replace(tzinfo=datetime.timezone.utc)
        return utc_dt < end_utc or utc_dt >= start_utc

    if rule == "nz":
        # New Zealand: last Sun Sep 02:00 std -> 1st Sun Apr 02:00 std (03:00 DST)
        end_std = datetime.datetime.combine(_nth_weekday(y, 4, 6, 1), datetime.time(2, 0))
        start_std = datetime.datetime.combine(_last_weekday(y, 9, 6), datetime.time(2, 0))
        end_utc = (end_std - std_delta).replace(tzinfo=datetime.timezone.utc)
        start_utc = (start_std - std_delta).replace(tzinfo=datetime.timezone.utc)
        return utc_dt < end_utc or utc_dt >= start_utc

    return False


# Canonical zones + alias map (lowercased keys)
_ZONES: list[tuple[tuple[str, ...], ZoneSpec]] = [
    # --- North America ---
    (("new york", "new york city", "nyc", "manhattan", "brooklyn", "new york usa"), ZoneSpec("New York", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("washington", "washington dc", "dc"), ZoneSpec("Washington, D.C.", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("boston",), ZoneSpec("Boston", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("miami",), ZoneSpec("Miami", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("atlanta",), ZoneSpec("Atlanta", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("philadelphia",), ZoneSpec("Philadelphia", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("detroit",), ZoneSpec("Detroit", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("toronto", "ottawa"), ZoneSpec("Toronto", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("montreal",), ZoneSpec("Montreal", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("chicago",), ZoneSpec("Chicago", -360, "us", "Central Standard Time", "Central Daylight Time")),
    (("dallas", "houston", "austin", "texas"), ZoneSpec("Dallas", -360, "us", "Central Standard Time", "Central Daylight Time")),
    (("denver", "colorado"), ZoneSpec("Denver", -420, "us", "Mountain Standard Time", "Mountain Daylight Time")),
    (("phoenix", "arizona"), ZoneSpec("Phoenix", -420, "none", "Mountain Standard Time")),
    (("los angeles", "la", "california", "hollywood"), ZoneSpec("Los Angeles", -480, "us", "Pacific Standard Time", "Pacific Daylight Time")),
    (("san francisco", "sf", "silicon valley", "san jose"), ZoneSpec("San Francisco", -480, "us", "Pacific Standard Time", "Pacific Daylight Time")),
    (("seattle",), ZoneSpec("Seattle", -480, "us", "Pacific Standard Time", "Pacific Daylight Time")),
    (("las vegas", "vegas"), ZoneSpec("Las Vegas", -480, "us", "Pacific Standard Time", "Pacific Daylight Time")),
    (("vancouver",), ZoneSpec("Vancouver", -480, "us", "Pacific Standard Time", "Pacific Daylight Time")),
    (("anchorage", "alaska"), ZoneSpec("Anchorage", -540, "us", "Alaska Standard Time", "Alaska Daylight Time")),
    (("honolulu", "hawaii"), ZoneSpec("Honolulu", -600, "none", "Hawaii Standard Time")),
    (("mexico city", "mexico"), ZoneSpec("Mexico City", -360, "none", "Central Standard Time")),

    # --- South America ---
    (("sao paulo", "rio", "rio de janeiro", "brazil"), ZoneSpec("Sao Paulo", -180, "none", "Brasilia Time")),
    (("buenos aires", "argentina"), ZoneSpec("Buenos Aires", -180, "none", "Argentina Time")),
    (("bogota", "colombia"), ZoneSpec("Bogota", -300, "none", "Colombia Time")),
    (("lima", "peru"), ZoneSpec("Lima", -300, "none", "Peru Time")),

    # --- Europe ---
    (("london", "uk", "united kingdom", "england", "britain", "manchester", "edinburgh"), ZoneSpec("London", 0, "eu", "Greenwich Mean Time", "British Summer Time")),
    (("dublin", "ireland"), ZoneSpec("Dublin", 0, "eu", "Greenwich Mean Time", "Irish Standard Time")),
    (("lisbon", "portugal"), ZoneSpec("Lisbon", 0, "eu", "Western European Time", "Western European Summer Time")),
    (("paris", "france"), ZoneSpec("Paris", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("berlin", "germany", "munich", "frankfurt"), ZoneSpec("Berlin", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("madrid", "barcelona", "spain"), ZoneSpec("Madrid", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("rome", "milan", "italy"), ZoneSpec("Rome", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("amsterdam", "netherlands", "holland"), ZoneSpec("Amsterdam", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("brussels", "belgium"), ZoneSpec("Brussels", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("zurich", "geneva", "switzerland"), ZoneSpec("Zurich", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("vienna", "austria"), ZoneSpec("Vienna", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("prague", "czech republic"), ZoneSpec("Prague", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("warsaw", "poland"), ZoneSpec("Warsaw", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("stockholm", "sweden"), ZoneSpec("Stockholm", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("oslo", "norway"), ZoneSpec("Oslo", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("copenhagen", "denmark"), ZoneSpec("Copenhagen", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("athens", "greece"), ZoneSpec("Athens", 120, "eu", "Eastern European Time", "Eastern European Summer Time")),
    (("helsinki", "finland"), ZoneSpec("Helsinki", 120, "eu", "Eastern European Time", "Eastern European Summer Time")),
    (("bucharest", "romania"), ZoneSpec("Bucharest", 120, "eu", "Eastern European Time", "Eastern European Summer Time")),
    (("kyiv", "kiev", "ukraine"), ZoneSpec("Kyiv", 120, "eu", "Eastern European Time", "Eastern European Summer Time")),
    (("istanbul", "ankara", "turkey"), ZoneSpec("Istanbul", 180, "none", "Turkey Time")),
    (("moscow", "russia"), ZoneSpec("Moscow", 180, "none", "Moscow Time")),

    # --- Middle East & Africa ---
    (("cairo", "egypt"), ZoneSpec("Cairo", 120, "none", "Eastern European Time")),
    (("johannesburg", "cape town", "south africa"), ZoneSpec("Johannesburg", 120, "none", "South Africa Standard Time")),
    (("lagos", "nigeria"), ZoneSpec("Lagos", 60, "none", "West Africa Time")),
    (("nairobi", "kenya"), ZoneSpec("Nairobi", 180, "none", "East Africa Time")),
    (("riyadh", "jeddah", "saudi arabia"), ZoneSpec("Riyadh", 180, "none", "Arabia Standard Time")),
    (("doha", "qatar"), ZoneSpec("Doha", 180, "none", "Arabia Standard Time")),
    (("dubai", "abu dhabi", "uae", "united arab emirates"), ZoneSpec("Dubai", 240, "none", "Gulf Standard Time")),
    (("tehran", "iran"), ZoneSpec("Tehran", 210, "none", "Iran Standard Time")),

    # --- Asia ---
    (("karachi", "lahore", "islamabad", "pakistan"), ZoneSpec("Karachi", 300, "none", "Pakistan Standard Time")),
    (("india", "new delhi", "delhi", "mumbai", "bombay", "bengaluru", "bangalore", "kolkata", "calcutta", "chennai", "hyderabad", "pune", "jaipur", "ahmedabad"), ZoneSpec("India", 330, "none", "India Standard Time")),
    (("colombo", "sri lanka"), ZoneSpec("Colombo", 330, "none", "Sri Lanka Standard Time")),
    (("kathmandu", "nepal"), ZoneSpec("Kathmandu", 345, "none", "Nepal Time")),
    (("dhaka", "bangladesh"), ZoneSpec("Dhaka", 360, "none", "Bangladesh Standard Time")),
    (("bangkok", "thailand"), ZoneSpec("Bangkok", 420, "none", "Indochina Time")),
    (("ho chi minh", "hanoi", "vietnam"), ZoneSpec("Vietnam", 420, "none", "Indochina Time")),
    (("jakarta", "indonesia"), ZoneSpec("Jakarta", 420, "none", "Western Indonesia Time")),
    (("singapore",), ZoneSpec("Singapore", 480, "none", "Singapore Time")),
    (("kuala lumpur", "malaysia"), ZoneSpec("Kuala Lumpur", 480, "none", "Malaysia Time")),
    (("manila", "philippines"), ZoneSpec("Manila", 480, "none", "Philippine Time")),
    (("hong kong",), ZoneSpec("Hong Kong", 480, "none", "Hong Kong Time")),
    (("taipei", "taiwan"), ZoneSpec("Taipei", 480, "none", "Taipei Standard Time")),
    (("beijing", "shanghai", "shenzhen", "china"), ZoneSpec("Beijing", 480, "none", "China Standard Time")),
    (("tokyo", "osaka", "kyoto", "japan"), ZoneSpec("Tokyo", 540, "none", "Japan Standard Time")),
    (("seoul", "south korea", "korea"), ZoneSpec("Seoul", 540, "none", "Korea Standard Time")),

    # --- Oceania ---
    (("perth",), ZoneSpec("Perth", 480, "none", "Australian Western Standard Time")),
    (("adelaide",), ZoneSpec("Adelaide", 570, "au", "Australian Central Standard Time", "Australian Central Daylight Time")),
    (("brisbane",), ZoneSpec("Brisbane", 600, "none", "Australian Eastern Standard Time")),
    (("sydney", "australia"), ZoneSpec("Sydney", 600, "au", "Australian Eastern Standard Time", "Australian Eastern Daylight Time")),
    (("melbourne", "canberra"), ZoneSpec("Melbourne", 600, "au", "Australian Eastern Standard Time", "Australian Eastern Daylight Time")),
    (("auckland", "wellington", "new zealand"), ZoneSpec("Auckland", 720, "nz", "New Zealand Standard Time", "New Zealand Daylight Time")),

    # --- Common timezone abbreviations ---
    (("utc",), ZoneSpec("UTC", 0, "none", "Coordinated Universal Time")),
    (("gmt",), ZoneSpec("GMT", 0, "none", "Greenwich Mean Time")),
    (("est", "us eastern", "eastern time"), ZoneSpec("Eastern Time", -300, "us", "Eastern Standard Time", "Eastern Daylight Time")),
    (("edt",), ZoneSpec("Eastern Daylight Time", -240, "none", "Eastern Daylight Time")),
    (("cst", "central time"), ZoneSpec("Central Time", -360, "us", "Central Standard Time", "Central Daylight Time")),
    (("mst", "mountain time"), ZoneSpec("Mountain Time", -420, "us", "Mountain Standard Time", "Mountain Daylight Time")),
    (("pst", "pacific time"), ZoneSpec("Pacific Time", -480, "us", "Pacific Standard Time", "Pacific Daylight Time")),
    (("pdt",), ZoneSpec("Pacific Daylight Time", -420, "none", "Pacific Daylight Time")),
    (("ist",), ZoneSpec("India", 330, "none", "India Standard Time")),
    (("cet",), ZoneSpec("Central European Time", 60, "eu", "Central European Time", "Central European Summer Time")),
    (("jst",), ZoneSpec("Japan", 540, "none", "Japan Standard Time")),
    (("kst",), ZoneSpec("Korea", 540, "none", "Korea Standard Time")),
    (("aest",), ZoneSpec("Australian Eastern Time", 600, "au", "Australian Eastern Standard Time", "Australian Eastern Daylight Time")),
    (("sgt",), ZoneSpec("Singapore", 480, "none", "Singapore Time")),
    (("gst",), ZoneSpec("Dubai", 240, "none", "Gulf Standard Time")),
]

_PLACE_MAP: dict[str, ZoneSpec] = {}
for _aliases, _spec in _ZONES:
    for _a in _aliases:
        _PLACE_MAP[_a] = _spec


def _clean_place(raw: str) -> str:
    s = re.sub(r"[.,?!'\"]+", " ", (raw or "").strip().lower())
    s = re.sub(r"^(?:the\s+|city\s+of\s+)+", "", s)
    s = re.sub(r"\s+(?:right\s+now|now|today|currently|at\s+the\s+moment|please)$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def lookup_zone(place: str) -> ZoneSpec | None:
    """Resolve a city, country, or timezone abbreviation to a ZoneSpec."""
    key = _clean_place(place)
    if not key:
        return None
    if key in _PLACE_MAP:
        return _PLACE_MAP[key]
    # Also try stripping trailing "city" / "time" / "zone"
    for suffix in (" city", " time", " timezone", " time zone"):
        if key.endswith(suffix):
            base = key[: -len(suffix)].strip()
            if base in _PLACE_MAP:
                return _PLACE_MAP[base]
    return None


def _to_utc(now: datetime.datetime) -> datetime.datetime:
    if now.tzinfo is None:
        return now.astimezone(datetime.timezone.utc)
    return now.astimezone(datetime.timezone.utc)


def format_world_clock(place: str, mode: str, now_local: datetime.datetime) -> tuple[bool, str]:
    """Return (found, spoken_reply) for the requested place and mode ('time'|'date'|'both')."""
    spec = lookup_zone(place)
    if spec is None:
        clean = _clean_place(place).title() or place.strip()
        return False, f"I don't have the timezone for {clean} built in yet."

    utc_dt = _to_utc(now_local)
    dst = _is_dst(utc_dt, spec)
    offset_min = spec.std_offset_min + (60 if dst else 0)
    tz_label = spec.dst_name if (dst and spec.dst_name) else spec.std_name
    tz = datetime.timezone(datetime.timedelta(minutes=offset_min))
    target_dt = utc_dt.astimezone(tz)

    h = target_dt.hour % 12 or 12
    ampm = "PM" if target_dt.hour >= 12 else "AM"
    time_str = f"{h}:{target_dt.minute:02d} {ampm}"
    date_str = f"{target_dt.strftime('%A')}, {target_dt.strftime('%B')} {target_dt.day}"

    local_date = now_local.date()
    day_note = f", on {date_str}" if target_dt.date() != local_date else ""

    if mode == "date":
        return True, f"In {spec.display}, it is {date_str}."
    if mode == "both":
        return True, f"In {spec.display}, it's {time_str} on {date_str}, {tz_label}."
    return True, f"In {spec.display}, it's {time_str}{day_note}, {tz_label}."
