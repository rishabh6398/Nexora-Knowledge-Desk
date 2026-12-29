"""Request budgets for the single-process public demo."""
import time
import threading
from collections import OrderedDict, deque
from fastapi import HTTPException, Request

class Guard:
    def __init__(self, per_minute=6, global_minute=20):
        self.per_minute = per_minute
        self.global_minute = global_minute
        self.lock = threading.Lock()
        self.clients = OrderedDict()
        self.all_requests = deque()
        self.slots = threading.BoundedSemaphore(2)
    def check(self, request: Request):
        # Using peer IP (or trusted server proxy processing) is best-effort; never
        # trust a raw client-supplied X-Forwarded-For header.
        ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with self.lock:
            while self.all_requests and now-self.all_requests[0] >= 60:
                self.all_requests.popleft()
            q = self.clients.setdefault(ip, deque())
            self.clients.move_to_end(ip)
            while len(self.clients)>512:
                self.clients.popitem(last=False)
            while q and now-q[0] >= 60:
                q.popleft()
            if len(q)>=self.per_minute or len(self.all_requests)>=self.global_minute:
                raise HTTPException(429,"Demo request limit reached. Wait a minute and try again.",headers={"Retry-After":"60"})
            q.append(now)
            self.all_requests.append(now)
    def __enter__(self):
        if not self.slots.acquire(blocking=False):
            raise HTTPException(429,"The demo is busy. Please try again shortly.",headers={"Retry-After":"10"})
        return self
    def __exit__(self,*args):
        self.slots.release()

class BodyLimit:
    """Reject oversized POST bodies even when Content-Length is absent."""
    def __init__(self, app, limit=8192):
        self.app, self.limit = app, limit
    async def __call__(self, scope, receive, send):
        if scope["type"]!="http" or scope["method"] not in {"POST","PUT","PATCH"}:
            return await self.app(scope,receive,send)
        from starlette.responses import JSONResponse
        lengths=[v for k,v in scope.get("headers",[]) if k==b"content-length"]
        try:
            if lengths and int(lengths[0])>self.limit:
                return await JSONResponse({"detail":"Request is too large."},status_code=413)(scope,receive,send)
        except ValueError:
            return await JSONResponse({"detail":"Invalid Content-Length."},status_code=400)(scope,receive,send)
        parts=[]; size=0
        while True:
            m=await receive()
            if m["type"]=="http.disconnect":return
            if m["type"]!="http.request":continue
            body=m.get("body",b"");size+=len(body)
            if size>self.limit:
                return await JSONResponse({"detail":"Request is too large."},status_code=413)(scope,receive,send)
            parts.append(body)
            if not m.get("more_body"):break
        delivered=False
        async def replay():
            nonlocal delivered
            if not delivered:
                delivered=True
                return {"type":"http.request","body":b"".join(parts),"more_body":False}
            return await receive()
        await self.app(scope,replay,send)
