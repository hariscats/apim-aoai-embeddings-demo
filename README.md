# apim-aoai-embeddings-demo

Demonstrates rate limiting behavior when calling Azure OpenAI embeddings through API Management.

## Purpose

Shows the difference between APIM and Azure OpenAI throttling:
- **APIM**: Fixed window counter (e.g., 1,000 TPM limit)
- **Azure OpenAI**: Sliding window (e.g., 24 RPM, 4,000 TPM limits)

## Setup

1. Install dependencies:
```bash
pip install httpx python-dotenv rich
```

2. Configure `.env` file:
```
APIM_BASE_URL="https://your-apim.azure-api.net"
APIM_SUBSCRIPTION_KEY="your-key"
APIM_API_PATH="/v1/openai/deployments/text-embedding-ada-002/embeddings?api-version=2023-05-15"
```

## Usage

Single request (view headers):
```bash
python src/apim_embeddings_probe.py --mode single
```

Load test (generate metrics.csv):
```bash
python src/apim_embeddings_probe.py --mode burst
```

## Output

- **Console**: Color-coded 429 sources (APIM vs Azure OpenAI)
- **metrics.csv**: Detailed throttling data with `throttle_source` column
- **Headers tracked**: Retry-After, remaining tokens/requests, rate limits

## Key Headers

**APIM**: `remaining-tokens`, `consumed-tokens`, `X-RateLimit-*`  
**Azure OpenAI**: `x-ratelimit-remaining-requests`, `x-ratelimit-remaining-tokens`