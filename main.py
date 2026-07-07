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
            instructions=(
        "You extract invoices into exact JSON. "
        "Return only data matching the provided schema. "
        "Do not add extra keys or explanation."
        "You are an invoice parser and return JSON that mathcned the contract stricly:\n"
        "-vendor: the biller's proper name, exactly as written.\n"
        " _currency: the ISO 4217 code (USD, EUR, GBP, INR, JPY) — the text may say 'euros', '₹', 'pounds sterling'.\n"
        "_total_amount: integer in the main unit, no separators or symbols. The text may spell it out  use 12,480 / Indian grouping 1,24,800 / 12K suffix.\n"
        "_invoice_date: normalize to YYYY-MM-DD."
        "_due_in_days: integer ( 'Net 30' ->30, 'payable within 45 days' ->45, 'due in two weeks' → 14).\n"
        "_is_paid: boolean inferred from wording ('paid in full' → true, 'awaiting payment' → false).\n"
        "_priority: one of low, normal, high, urgent.Read the cue carefulley:" \
        " 'urgent', 'immediate', 'asap', 'rush', 'same day', 'overnight', 'critical', 'overdue', 'final notice' ->urgent"\
        " 'low priority', 'when convenient', 'no rush', 'not urgent', 'at your convenience' ->low"\
        " 'high priority', 'expedite', 'priority', 'pay immediately', 'due today', 'fast track', 'priority processing' ->high"
        " 'standard terms', 'routine' - >normal"
        "_contact_email: lowercased.\n"
        "_line_items: array of { sku, quantity, unit_price } in the order they appear; unit_price is an integer.\n"
        "_item_count: number of line items.)\n")
            # input=[
            #     {
            #         "role": "system",
            #         "content": "Extract the invoice fields exactly and return only valid JSON that matches the schema.",
            #     },
            #     {
            #         "role": "user",
            #         "content": text,
            #     },
            # ],
            input= text,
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