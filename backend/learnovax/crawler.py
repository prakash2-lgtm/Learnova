"""
Playwright-based crawler for the Search Agent.

Crawls a company URL plus optional job-board search URLs, extracts visible text,
and adds a "vertical-sensing" hint that boosts the LLM's awareness of industrial
standards relevant to the detected vertical.

Notes:
- Job boards (LinkedIn, Workday) often gate content behind login. We fetch
  what we can with a headless browser; if a page returns a login wall, we
  log that fact and continue. Production deployments that need authenticated
  scraping should plug in a session-cookie loader here.
- We use the async Playwright API so this composes cleanly with LangGraph's
  async runtime.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Iterable

from .observability import log_agent_activity

log = logging.getLogger(__name__)


# Keyword -> vertical -> required industrial standards.
# Extend as you onboard new domains.
VERTICAL_RULES: dict[str, dict[str, list[str]]] = {
    "automotive": {
        "keywords": ["automotive", "ecu", "vehicle", "powertrain", "adas", "in-vehicle"],
        "standards": ["AUTOSAR", "ISO 26262", "ASPICE", "MISRA C"],
    },
    "medical": {
        "keywords": ["medical device", "fda", "clinical", "patient", "diagnostic"],
        "standards": ["IEC 62304", "ISO 13485", "ISO 14971", "HIPAA"],
    },
    "fintech": {
        "keywords": ["banking", "payments", "trading", "kyc", "aml", "ledger"],
        "standards": ["PCI-DSS", "SOC 2", "ISO 27001", "PSD2"],
    },
    "industrial-iot": {
        "keywords": ["scada", "plc", "industrial", "manufacturing", "ot security"],
        "standards": ["IEC 62443", "OPC-UA", "Modbus"],
    },
}


@dataclass
class CrawlResult:
    url: str
    raw_text: str
    detected_vertical: str = "general-saas"
    vertical_standards: list[str] = field(default_factory=list)
    pages_visited: list[str] = field(default_factory=list)


def _detect_vertical(text: str) -> tuple[str, list[str]]:
    lower = text.lower()
    for vertical, cfg in VERTICAL_RULES.items():
        if any(kw in lower for kw in cfg["keywords"]):
            return vertical, list(cfg["standards"])
    return "general-saas", []


def _build_vertical_hint(vertical: str, standards: list[str]) -> str:
    if not standards:
        return ""
    return (
        f"\n\n[VERTICAL-SENSING HINT — detected vertical: {vertical}]\n"
        f"Pay special attention to these industrial standards if mentioned or "
        f"implied in the text above: {', '.join(standards)}.\n"
    )


@log_agent_activity("crawler.crawl")
async def crawl_company(
    company_url: str,
    job_board_urls: Iterable[str] = (),
    *,
    max_pages: int = 5,
    timeout_ms: int = 20_000,
) -> CrawlResult:
    """
    Crawl `company_url` plus any extra `job_board_urls` and return aggregated text
    plus a vertical-sensing hint appended at the end.
    """
    # Lazy import — Playwright is heavy and not needed for unit tests.
    from playwright.async_api import async_playwright

    visited: list[str] = []
    chunks: list[str] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36 LearnovaXBot/1.0"
            ),
        )
        page = await context.new_page()

        urls = [company_url, *list(job_board_urls)][:max_pages]
        for url in urls:
            try:
                await page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
                # Give SPAs a beat to render.
                await asyncio.sleep(1.0)
                text = await page.evaluate("() => document.body ? document.body.innerText : ''")
                text = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
                if text:
                    chunks.append(f"=== {url} ===\n{text}")
                    visited.append(url)
                else:
                    log.warning("Empty body from %s (possible login wall)", url)
            except Exception as e:
                log.warning("Failed to crawl %s: %s", url, e)

        await context.close()
        await browser.close()

    raw_text = "\n\n".join(chunks)
    vertical, standards = _detect_vertical(raw_text)
    raw_text += _build_vertical_hint(vertical, standards)

    return CrawlResult(
        url=company_url,
        raw_text=raw_text,
        detected_vertical=vertical,
        vertical_standards=standards,
        pages_visited=visited,
    )
