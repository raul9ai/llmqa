"""Thin Playwright adapter that drives a web chat widget (optional extra).

Install: `uv sync --extra playwright` then `uv run playwright install chromium`.
UNVERIFIED: not exercised in this repo (no browser/widget available offline). It uses only
the stable sync API: sync_playwright, chromium.launch, Page.goto/fill/press/click, Locator.
Selectors are per-client configuration; contexts/citations are not observable from the UI.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel

from llmqa.targets.base import BaseTarget, TargetResponse


class PlaywrightChatConfig(BaseModel):
    name: str = "playwright-chat"
    url: str
    input_selector: str
    answer_selector: str  # matches every assistant message; the last one is the reply
    submit_selector: str | None = None  # press Enter when omitted
    timeout_ms: int = 30_000
    headless: bool = True


class PlaywrightChatTarget(BaseTarget):
    def __init__(self, config: PlaywrightChatConfig) -> None:
        self.config = config
        self.name = config.name

    def ask(self, question: str, **kwargs: Any) -> TargetResponse:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("install the extra: uv sync --extra playwright") from exc

        cfg = self.config
        started = time.perf_counter()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=cfg.headless)
            try:
                page = browser.new_page()
                page.set_default_timeout(cfg.timeout_ms)
                page.goto(cfg.url)
                answers = page.locator(cfg.answer_selector)
                before = answers.count()
                page.fill(cfg.input_selector, question)
                if cfg.submit_selector:
                    page.click(cfg.submit_selector)
                else:
                    page.press(cfg.input_selector, "Enter")
                page.wait_for_function(
                    "([sel, n]) => document.querySelectorAll(sel).length > n",
                    arg=[cfg.answer_selector, before],
                )
                answer = answers.last.inner_text()
            finally:
                browser.close()
        return TargetResponse(answer=answer, latency_s=time.perf_counter() - started)
