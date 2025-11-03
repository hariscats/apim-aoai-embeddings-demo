#!/usr/bin/env python3

"""
Probe embeddings behind Azure API Management (APIM) and distinguish APIM vs backend (Azure OpenAI) throttling.

Demonstrates rate limiting headers from:
- APIM layer (X-RateLimit-* headers)
- Azure OpenAI backend (x-ratelimit-* headers)

Outputs:
  --mode single : prints all rate limiting headers + latency
  --mode burst  : writes metrics.csv with detailed header tracking

Dependencies:
  pip install httpx python-dotenv rich
"""

from __future__ import annotations
import os
import csv
import time
import random
import argparse
from pathlib import Path
from contextlib import asynccontextmanager
import asyncio
import httpx
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

console = Console()

# ------------------------------------------------------------
# Load environment from .env (required)
# ------------------------------------------------------------
load_dotenv(dotenv_path=".env", override=True)

def require(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise SystemExit(f"Missing required variable: {name} (check .env)")
    return v


# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
APIM_BASE = require("APIM_BASE_URL").rstrip("/")
APIM_PATH = os.getenv("APIM_API_PATH", "/openai/v1/embeddings")
APIM_KEY  = require("APIM_SUBSCRIPTION_KEY")

MODEL = os.getenv("AZURE_OPENAI_DEPLOYMENT", "text-embedding-ada-002")
DIMS  = int(os.getenv("AZURE_OPENAI_EMBEDDING_DIMENSIONS", "1536"))

CONCURRENCY = int(os.getenv("CONCURRENCY", "16"))
RAMP        = int(os.getenv("RAMP_SECONDS", "20"))
STEADY      = int(os.getenv("STEADY_SECONDS", "60"))
BURST       = int(os.getenv("BURST_SECONDS", "20"))

# Simple test inputs
# Longer test inputs to consume more tokens (each ~100-150 tokens)
TEST_INPUTS = [
    """Azure API Management acts as a facade for backend services, providing a unified entry point for all clients. 
    It handles authentication, authorization, throttling, caching, and transformation of requests and responses. 
    With built-in support for OpenAI and Azure OpenAI services, APIM can manage rate limits, implement retry logic, 
    and provide detailed analytics on API usage patterns. This helps organizations maintain control over their AI workloads 
    while ensuring optimal performance and cost management through intelligent request routing and load balancing.""",
    
    """Embedding models transform text into high-dimensional vectors that capture semantic meaning and relationships. 
    These vectors enable similarity searches, clustering, and classification tasks by representing concepts in a 
    mathematical space where distance corresponds to semantic similarity. Modern embedding models like text-embedding-ada-002 
    produce 1536-dimensional vectors that can be used for recommendation systems, content moderation, semantic search, 
    and knowledge retrieval applications. The quality of embeddings directly impacts the performance of downstream tasks.""",
    
    """Rate limiting protects backend services from being overwhelmed by excessive requests. It implements various strategies 
    including token bucket algorithms, sliding windows, and fixed windows to control request flow. When limits are exceeded, 
    services return HTTP 429 status codes with Retry-After headers indicating when clients should retry. Exponential backoff 
    with jitter helps prevent thundering herd problems where multiple clients retry simultaneously. Proper rate limit handling 
    ensures fair resource allocation and maintains service stability under high load conditions.""",
    
    """Cloud-native applications leverage managed services to handle scalability, reliability, and security concerns. 
    By using services like Azure OpenAI through API Management, developers can focus on business logic while the platform 
    handles infrastructure complexities. This includes automatic scaling, fault tolerance, monitoring, and compliance. 
    The combination of APIM and Azure OpenAI provides enterprise-grade AI capabilities with governance, security, and 
    observability built in. Organizations can track usage, implement chargebacks, and ensure compliance with data regulations.""",
    
    """Observability in distributed systems requires comprehensive monitoring of requests, responses, and system behavior. 
    Rate limiting headers provide crucial insights into system capacity and current load. Headers like x-ratelimit-remaining-tokens 
    and x-ratelimit-remaining-requests from Azure OpenAI, combined with APIM's custom headers, enable intelligent client behavior. 
    Applications can proactively adjust their request patterns based on these signals, implementing circuit breakers and 
    adaptive throttling to maintain system stability while maximizing throughput within allocated limits."""
]


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def _full_jitter_backoff(attempt: int, cap: float = 30.0) -> float:
    """Exponential backoff with full jitter as recommended by OpenAI"""
    base = min(cap, 2 ** attempt)
    return random.uniform(0, base)

def _get_header(h: httpx.Headers, *names: str):
    """Get first matching header from list of possible names"""
    for n in names:
        v = h.get(n)
        if v is not None:
            return v
    return None

def parse_rate_limit_headers(headers: httpx.Headers) -> dict:
    """Parse all rate limiting related headers from both APIM and Azure OpenAI"""
    return {
        # Standard HTTP Headers (RFC 6585, RFC 7231)
        "retry_after": _get_header(headers, "Retry-After", "retry-after"),
        
        # APIM Layer Headers (including token limit policy headers)
        "apim_rate_limit": _get_header(headers, "X-RateLimit-Limit"),
        "apim_remaining": _get_header(headers, "X-RateLimit-Remaining", "X-APIM-Remaining", "RemainingCalls"),
        "apim_reset": _get_header(headers, "X-RateLimit-Reset"),
        "apim_retry_after": _get_header(headers, "X-APIM-Retry-After"),
        
        # APIM Token Limit Policy Headers (from your llm-token-limit policy)
        "apim_remaining_tokens": _get_header(headers, "remaining-tokens"),
        "apim_consumed_tokens": _get_header(headers, "consumed-tokens"),
        "apim_remaining_quota_tokens": _get_header(headers, "remaining-quota-tokens"),
        
        # Azure OpenAI Backend Headers
        "aoai_remaining_requests": _get_header(headers, "x-ratelimit-remaining-requests"),
        "aoai_remaining_tokens": _get_header(headers, "x-ratelimit-remaining-tokens"),
        "aoai_limit_requests": _get_header(headers, "x-ratelimit-limit-requests"),
        "aoai_limit_tokens": _get_header(headers, "x-ratelimit-limit-tokens"),
        "aoai_reset_requests": _get_header(headers, "x-ratelimit-reset-requests"),
        "aoai_reset_tokens": _get_header(headers, "x-ratelimit-reset-tokens"),
        
        # Azure OpenAI Metadata
        "aoai_request_id": _get_header(headers, "x-request-id", "x-ms-request-id"),
        "aoai_region": _get_header(headers, "x-ms-region"),
        "aoai_model_version": _get_header(headers, "x-ms-model-version"),
    }


# ------------------------------------------------------------
# APIM Client / Request
# ------------------------------------------------------------
@asynccontextmanager
async def apim_client():
    headers = {
        "api-key": APIM_KEY,
        "Content-Type": "application/json",
    }
    timeout = httpx.Timeout(60.0)
    async with httpx.AsyncClient(base_url=APIM_BASE, headers=headers, timeout=timeout) as client:
        yield client

async def post_embeddings(client: httpx.AsyncClient, model: str, inputs: list[str], dims: int | None = None, max_retries=8):
    """
    Post embeddings request with automatic retry on 429 using exponential backoff with jitter.
    Returns tuple of (response_data, rate_limit_info, retry_count, all_attempts)
    """
    body = {"input": inputs}
    # Don't send dimensions for text-embedding-ada-002
    # if dims is not None:
    #     body["dimensions"] = dims

    attempt = 0
    total_wait_time = 0
    all_attempts = []  # Track all attempts including 429s
    
    while True:
        t0 = time.perf_counter()
        resp = await client.post(APIM_PATH, json=body)
        request_time = time.perf_counter() - t0
        
        rate_limit_info = parse_rate_limit_headers(resp.headers)
        rate_limit_info["status"] = resp.status_code
        rate_limit_info["request_time_ms"] = int(request_time * 1000)
        rate_limit_info["retry_attempt"] = attempt
        rate_limit_info["total_wait_time_s"] = round(total_wait_time, 2)
        
        # Determine throttling source for 429s
        throttle_source = ""
        if resp.status_code == 429:
            # Check for Azure OpenAI throttling indicators
            # Azure OpenAI uses sliding window and will have x-ratelimit headers
            if (rate_limit_info.get("aoai_remaining_requests") == "0" or 
                rate_limit_info.get("aoai_remaining_tokens") == "0" or
                rate_limit_info.get("aoai_limit_requests") or
                rate_limit_info.get("aoai_limit_tokens")):
                throttle_source = "Azure OpenAI"
                console.print("[red bold]→ 429 from Azure OpenAI (sliding window)[/red bold]")
                console.print(f"  [dim]Remaining requests: {rate_limit_info.get('aoai_remaining_requests', 'N/A')}[/dim]")
                console.print(f"  [dim]Remaining tokens: {rate_limit_info.get('aoai_remaining_tokens', 'N/A')}[/dim]")
            # Check for APIM throttling indicators
            # APIM uses fixed window counter and will have different headers
            elif (rate_limit_info.get("apim_remaining") == "0" or 
                  rate_limit_info.get("apim_remaining_tokens") == "0" or
                  rate_limit_info.get("apim_consumed_tokens") or
                  not rate_limit_info.get("aoai_request_id")):  # No Azure OpenAI request ID means it didn't reach backend
                throttle_source = "APIM"
                console.print("[orange3 bold]→ 429 from APIM (fixed window counter)[/orange3 bold]")
                console.print(f"  [dim]Remaining tokens: {rate_limit_info.get('apim_remaining_tokens', 'N/A')}[/dim]")
                console.print(f"  [dim]Consumed tokens: {rate_limit_info.get('apim_consumed_tokens', 'N/A')}[/dim]")
            else:
                # If we can't determine, check if request reached Azure OpenAI
                if rate_limit_info.get("aoai_request_id"):
                    throttle_source = "Azure OpenAI"
                    console.print("[red]→ 429 likely from Azure OpenAI[/red]")
                else:
                    throttle_source = "APIM"
                    console.print("[orange3]→ 429 likely from APIM[/orange3]")
        
        rate_limit_info["throttle_source"] = throttle_source
        
        # Record this attempt
        all_attempts.append(rate_limit_info.copy())

        if resp.status_code != 429:
            resp.raise_for_status()
            return resp.json(), rate_limit_info, attempt, all_attempts

        if attempt >= max_retries:
            return {"error": "rate_limited", "attempts": attempt}, rate_limit_info, attempt, all_attempts

        # Determine wait time based on headers or backoff strategy
        wait_time = 0
        retry_after = rate_limit_info.get("retry_after") or rate_limit_info.get("apim_retry_after")
        
        if retry_after:
            if retry_after.isdigit():
                wait_time = int(retry_after)
                console.print(f"[yellow]  Retry-After header: {wait_time}s[/yellow]")
            else:
                wait_time = _full_jitter_backoff(attempt)
                console.print(f"[yellow]  Using exponential backoff: {wait_time:.2f}s[/yellow]")
        else:
            wait_time = _full_jitter_backoff(attempt)
            console.print(f"[yellow]  No Retry-After, using exponential backoff: {wait_time:.2f}s[/yellow]")
        
        total_wait_time += wait_time
        await asyncio.sleep(wait_time)
        attempt += 1


# ------------------------------------------------------------
# Workloads
# ------------------------------------------------------------
async def single_call():
    """Single call mode - demonstrates all rate limiting headers"""
    line = TEST_INPUTS[0]  # Use first test input
    
    console.print("\n[bold cyan]Making single embedding request...[/bold cyan]")
    console.print(f"Input: '{line[:50]}...' (length: {len(line)} chars)\n")
    
    async with apim_client() as client:
        t0 = time.perf_counter()
        data, info, retries, all_attempts = await post_embeddings(client, MODEL, [line])
        dur = (time.perf_counter() - t0) * 1000

    # Create a rich table to display headers
    table = Table(title="Rate Limiting Headers", show_header=True)
    table.add_column("Header Type", style="cyan", no_wrap=True)
    table.add_column("Header Name", style="yellow")
    table.add_column("Value", style="green")
    
    # Standard Headers
    table.add_row("Standard", "Status Code", str(info["status"]))
    table.add_row("Standard", "Retry-After", info.get("retry_after") or "—")
    
    # APIM Headers (Fixed Window Counter)
    table.add_section()
    table.add_row("[bold]APIM (Fixed Window)", "Rate Limit", info.get("apim_rate_limit") or "—")
    table.add_row("APIM", "Remaining Calls", info.get("apim_remaining") or "—")
    table.add_row("APIM", "Reset Time", info.get("apim_reset") or "—")
    table.add_row("APIM", "APIM Retry-After", info.get("apim_retry_after") or "—")
    
    # APIM Token Policy Headers
    table.add_row("APIM Token Policy", "Remaining Tokens", info.get("apim_remaining_tokens") or "—")
    table.add_row("APIM Token Policy", "Consumed Tokens", info.get("apim_consumed_tokens") or "—")
    table.add_row("APIM Token Policy", "Remaining Quota", info.get("apim_remaining_quota_tokens") or "—")
    
    # Azure OpenAI Headers (Sliding Window)
    table.add_section()
    table.add_row("[bold]Azure OpenAI (Sliding)", "Remaining Requests", info.get("aoai_remaining_requests") or "—")
    table.add_row("Azure OpenAI", "Remaining Tokens", info.get("aoai_remaining_tokens") or "—")
    table.add_row("Azure OpenAI", "Request Limit", info.get("aoai_limit_requests") or "—")
    table.add_row("Azure OpenAI", "Token Limit", info.get("aoai_limit_tokens") or "—")
    table.add_row("Azure OpenAI", "Reset Requests", info.get("aoai_reset_requests") or "—")
    table.add_row("Azure OpenAI", "Reset Tokens", info.get("aoai_reset_tokens") or "—")
    
    # Metadata
    table.add_section()
    table.add_row("Metadata", "Request ID", info.get("aoai_request_id") or "—")
    table.add_row("Metadata", "Region", info.get("aoai_region") or "—")
    table.add_row("Metadata", "Model Version", info.get("aoai_model_version") or "—")
    
    console.print(table)
    
    # Performance metrics
    console.print(f"\n[bold]Performance Metrics:[/bold]")
    console.print(f"  Total Latency: {int(dur)}ms")
    console.print(f"  Request Time: {info.get('request_time_ms')}ms")
    console.print(f"  Retry Attempts: {retries}")
    console.print(f"  Total Wait Time: {info.get('total_wait_time_s')}s")
    
    if isinstance(data, dict) and data.get("data"):
        console.print(f"  Embedding Length: {len(data['data'][0]['embedding'])} dimensions")
        
    # Show rate limiting mechanism
    console.print(f"\n[bold]Rate Limiting Mechanisms:[/bold]")
    console.print("  • APIM: Fixed window counter (resets at fixed intervals)")
    console.print("  • Azure OpenAI: Sliding window (continuous rate tracking)")
    
    # If there were retries, show them
    if len(all_attempts) > 1:
        console.print(f"\n[bold]Retry History:[/bold]")
        for i, attempt in enumerate(all_attempts):
            if attempt['status'] == 429:
                console.print(f"  Attempt {i+1}: 429 from {attempt.get('throttle_source', 'Unknown')}")
            else:
                console.print(f"  Attempt {i+1}: {attempt['status']} - Success")


async def burst_profile():
    """Burst mode - generates load and tracks rate limiting behavior"""
    out = Path("metrics.csv").open("w", newline="", encoding="utf-8")
    wr = csv.DictWriter(out, fieldnames=[
        "ts", "phase", "status", "throttle_source", "dur_s", "retry_attempts", "total_wait_s",
        "apim_remaining", "apim_remaining_tokens", "apim_consumed_tokens", "apim_retry_after", 
        "aoai_remaining_requests", "aoai_remaining_tokens",
        "aoai_limit_requests", "aoai_limit_tokens",
        "retry_after", "aoai_request_id", "aoai_region",
        "embedding_dims", "is_retry"
    ])
    wr.writeheader()

    async def worker(line: str, phase: str):
        t0 = time.perf_counter()
        try:
            async with apim_client() as client:
                data, info, retries, all_attempts = await post_embeddings(client, MODEL, [line])
            dur = time.perf_counter() - t0
            
            # Write all attempts including 429s
            for i, attempt_info in enumerate(all_attempts):
                is_final = (i == len(all_attempts) - 1)
                dims = len(data["data"][0]["embedding"]) if is_final and isinstance(data, dict) and data.get("data") else 0
                
                wr.writerow({
                    "ts": time.time(),
                    "phase": phase,
                    "status": attempt_info["status"],
                    "throttle_source": attempt_info.get("throttle_source", ""),
                    "dur_s": f"{dur:.3f}" if is_final else f"{attempt_info['request_time_ms']/1000:.3f}",
                    "retry_attempts": attempt_info["retry_attempt"],
                    "total_wait_s": attempt_info.get("total_wait_time_s", 0),
                    "apim_remaining": attempt_info.get("apim_remaining") or "",
                    "apim_remaining_tokens": attempt_info.get("apim_remaining_tokens") or "",
                    "apim_consumed_tokens": attempt_info.get("apim_consumed_tokens") or "",
                    "apim_retry_after": attempt_info.get("apim_retry_after") or "",
                    "aoai_remaining_requests": attempt_info.get("aoai_remaining_requests") or "",
                    "aoai_remaining_tokens": attempt_info.get("aoai_remaining_tokens") or "",
                    "aoai_limit_requests": attempt_info.get("aoai_limit_requests") or "",
                    "aoai_limit_tokens": attempt_info.get("aoai_limit_tokens") or "",
                    "retry_after": attempt_info.get("retry_after") or "",
                    "aoai_request_id": attempt_info.get("aoai_request_id") or "",
                    "aoai_region": attempt_info.get("aoai_region") or "",
                    "embedding_dims": dims,
                    "is_retry": "Yes" if i > 0 else "No"
                })
                
        except Exception as e:
            console.print(f"[red]Worker error: {e}[/red]")

    async def phase(name: str, seconds: int, concurrency: int):
        console.print(f"\n[bold cyan]Phase: {name} - Concurrency: {concurrency}[/bold cyan]")
        for s in range(seconds):
            # Cycle through test inputs
            await asyncio.gather(*(worker(TEST_INPUTS[(s+i) % len(TEST_INPUTS)], name) for i in range(concurrency)))
            await asyncio.sleep(1)

    console.print("[bold green]Starting burst profile test...[/bold green]")
    console.print("\n[dim]Rate Limiting Mechanisms:[/dim]")
    console.print("[dim]• APIM: Fixed window counter (1,000 TPM limit)[/dim]")
    console.print("[dim]• Azure OpenAI: Sliding window (24 RPM, 4,000 TPM limits)[/dim]")
    
    # Ramp up phase
    console.print("\n[yellow]Starting ramp-up phase...[/yellow]")
    for c in range(1, CONCURRENCY + 1):
        await phase("ramp", 1, c)

    # Steady state phase
    console.print("\n[yellow]Starting steady state phase...[/yellow]")
    await phase("steady", STEADY, CONCURRENCY)
    
    # Burst phase
    console.print("\n[yellow]Starting burst phase (2x concurrency)...[/yellow]")
    await phase("burst", BURST, CONCURRENCY * 2)

    out.close()
    console.print("\n[bold green]✓ Wrote metrics.csv[/bold green]")
    console.print("[dim]Look for 'throttle_source' column to see APIM vs Azure OpenAI 429s[/dim]")


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="Test Azure OpenAI embeddings via APIM and demonstrate rate limiting headers"
    )
    p.add_argument("--mode", choices=["single", "burst"], default="single",
                   help="single: show all headers | burst: generate load and track throttling")
    args = p.parse_args()

    if args.mode == "single":
        asyncio.run(single_call())
    else:
        asyncio.run(burst_profile())


if __name__ == "__main__":
    main()
