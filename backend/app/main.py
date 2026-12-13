from fastapi import FastAPI

app = FastAPI(title="CS Agent Demo")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}
