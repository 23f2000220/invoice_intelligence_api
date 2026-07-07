import os
import json
from fastapi import FastAPI, HTTPException, Request
from openai import OpenAI

app = FastAPI()

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ.get("OPENAI_BASE_URL", "https://aipipe.org/openai/v1"),
)
@app.post("/")
async def extract_invoice(request: Request):
    payload = await request.json()
    text = payload.get("text", "")
    schema = payload.get("schema")

    if not schema:
        raise HTTPException(status_code=400, detail="Missing schema")

    try:
        resp = client.responses.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            instructions="""
You extract invoices into exact JSON.

Return only data matching the provided schema. Do not add extra keys or explanation.

Extraction rules:
- vendor: the biller's proper name, exactly as written.
- currency: ISO 4217 code (USD, EUR, GBP, INR, JPY). Map words like euros, pounds sterling, and symbols like ₹ accordingly.
- total_amount: integer in the main unit, with no separators or symbols. Handle spelled-out numbers, Indian grouping, and K suffixes.
- invoice_date: normalize to YYYY-MM-DD.
- due_in_days: integer. Examples: Net 30 -> 30, payable within 45 days -> 45, due in two weeks -> 14.
- is_paid: boolean inferred from wording. Paid in full -> true. Awaiting payment -> false.
- priority: one of low, normal, high, urgent.

Priority rules:
- urgent: urgent, immediate, asap, rush, same day, overnight, critical, overdue, final notice.
- high: high priority, expedite, priority, pay immediately, due today, fast track, priority processing.
- low: low priority, when convenient, no rush, not urgent, at your convenience, standard terms, routine, standard, normal processing, no hurry, whenever convenient.
- normal: only when the text has no urgency cue and no low-priority cue.
Important: if any low-priority cue appears, output low, not normal.

- contact_email: lowercased.
- line_items: array of {sku, quantity, unit_price} in the order they appear; unit_price is an integer.
- item_count: number of line items.

Return only valid JSON matching the schema.
""",
            input=text,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "invoice_extraction",
                    "schema": schema,
                    "strict": True,
                }
            },
        )
        return json.loads(resp.output_text)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))