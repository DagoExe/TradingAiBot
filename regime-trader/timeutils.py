"""
timeutils.py
============
Drop-in replacements for the deprecated ``datetime.datetime.utcnow()`` and
``datetime.datetime.utcfromtimestamp()`` (scheduled for removal in future
Python versions) that preserve their NAIVE-UTC semantics, so existing
comparisons and subtractions against other naive datetimes keep working.

For pandas, use ``pd.Timestamp.now(tz="UTC")`` directly in place of the
deprecated ``pd.Timestamp.utcnow()`` — both are tz-aware UTC.
"""

from __future__ import annotations

import datetime


def utcnow() -> datetime.datetime:
    """Naive UTC now — same semantics as the deprecated ``datetime.utcnow()``."""
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def utcfromtimestamp(ts: float) -> datetime.datetime:
    """Naive UTC from epoch seconds — same as deprecated ``utcfromtimestamp()``."""
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).replace(tzinfo=None)
