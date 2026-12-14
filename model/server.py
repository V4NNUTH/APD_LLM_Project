"""Model service: serves the tiny GPT over HTTP.

Run:  uvicorn server:app --host 0.0.0.0 --port 8001
Try:  curl -X POST localhost:8001/generate -H 'Content-Type: application/json' \
           -d '{"prompt": "ROMEO:"}'
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from inference import Generator

app = FastAPI(title="TinyGPT model service")
generator = Generator()


class GenerateRequest(BaseModel):
    prompt: str = Field(..., max_length=2000)
    max_new_tokens: int = Field(200, ge=1, le=1000)
    temperature: float = Field(0.8, gt=0, le=2.0)
    top_k: int = Field(40, ge=1, le=200)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"model": "TinyGPT (character level)", "parameters": generator.n_params,
            "vocab_size": len(generator.chars), **generator.config}


@app.post("/generate")
def generate(req: GenerateRequest):
    return generator.generate(req.prompt, req.max_new_tokens, req.temperature, req.top_k)
