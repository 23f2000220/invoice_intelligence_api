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
            input=[
                {
                    "role": "system",
                    "content": "Extract the invoice fields exactly and return only valid JSON that matches the schema.",
                },
                {
                    "role": "user",
                    "content": text,
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "invoice_extraction",
                    "schema": schema,
                    "strict": True,
                },
            },
        )

        content = resp.output_text
        return json.loads(content)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))