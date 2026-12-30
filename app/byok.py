"""Request-only visitor authentication and response security headers."""
from dataclasses import dataclass,field
import re
import os
from fastapi import HTTPException, Request
from . import llm

@dataclass(frozen=True)
class Credentials:
    mode: str
    source: str
    key: str | None = field(default=None,repr=False)

def resolve(request:Request)->Credentials:
    """Only the Authorization header is accepted; never a URL or JSON field."""
    mode=request.headers.get("x-nexora-mode","").strip().lower()
    auth=request.headers.get("authorization","")
    if mode not in {"","preview","byok","hosted"}:
        raise HTTPException(400,"Invalid execution mode.")
    if auth:
        if mode not in {"","byok"}:raise HTTPException(400,"Use the BYOK mode when supplying an API key.")
        # Never include any part of a rejected header in a validation error.
        m=re.fullmatch(r"Bearer (sk-[A-Za-z0-9_-]{18,500})",auth,re.IGNORECASE)
        if not m:raise HTTPException(400,"Enter a valid-format OpenAI API project key.")
        return Credentials("openai","byok",m.group(1))
    if mode=="byok":
        raise HTTPException(400,"An OpenAI API key is required for this live run.")
    if mode=="preview":return Credentials("local","preview")
    configured=llm.mode()
    if mode=="hosted" and configured!="openai":
        raise HTTPException(400,"Hosted AI is not configured. Use preview or your own API key.")
    return Credentials(configured,"hosted" if configured=="openai" else "preview",os.getenv("OPENAI_API_KEY","").strip() if configured=="openai" else None)

class SecurityHeaders:
    def __init__(self,app):self.app=app
    async def __call__(self,scope,receive,send):
        if scope["type"]!="http":return await self.app(scope,receive,send)
        async def forward(message):
            if message["type"]=="http.response.start":
                headers=list(message.get("headers",[]))
                # No third-party scripts, embedded frames, form posts or external
                # browser network requests. API traffic stays same-origin.
                extra=[
                    (b"content-security-policy",b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'; object-src 'none'"),
                    (b"referrer-policy",b"no-referrer"),
                    (b"x-content-type-options",b"nosniff"),
                    (b"x-frame-options",b"DENY"),
                ]
                if scope["path"]=="/" or scope["path"].startswith("/api/"):
                    headers=[(k,v) for k,v in headers if k.lower()!=b"cache-control"]
                    extra.append((b"cache-control",b"no-store, no-transform"))
                message["headers"]=headers+extra
            await send(message)
        await self.app(scope,receive,forward)
