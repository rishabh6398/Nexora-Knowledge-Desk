"""Request-local measurements. No implicit capture of arguments or exceptions."""
from contextlib import contextmanager
from time import perf_counter_ns
from . import llm

QUERY_STAGES=("guardrails","scope","document_index","query_embedding","retrieval","filter","context","answer","review","citations","response")
INGEST_STAGES=("parse","chunk","embedding","index")

class TraceCancelled(Exception):pass

class Trace:
    def __init__(self,kind,on_event=None):
        self.kind=kind
        self.on_event=on_event
        self.started=perf_counter_ns()
        self.events=[]
    def emit(self,stage,status,detail,metadata=None,duration_ms=None):
        event={"stage":stage,"status":status,"detail":detail,
            "elapsed_ms":round((perf_counter_ns()-self.started)/1e6,3),
            "duration_ms":duration_ms,"metadata":metadata or {}}
        self.events.append(event)
        if self.on_event:self.on_event(event)
    @contextmanager
    def step(self,stage,detail,metadata=None):
        started=perf_counter_ns()
        before=llm.usage_snapshot()
        state={"metadata":dict(metadata or {}),"detail":detail,"status":"done"}
        self.emit(stage,"running",detail)
        try:
            yield state
        except TraceCancelled:
            raise
        except Exception:
            # No exception messages, prompts, headers, raw payloads or stack traces.
            after=llm.usage_snapshot()
            delta={k:after.get(k,0)-before.get(k,0) for k in ("calls","input_tokens","output_tokens","provider_ms")}
            self.emit(stage,"error","Stage did not complete.",{"provider_usage":delta} if delta["calls"] else {},round((perf_counter_ns()-started)/1e6,3))
            raise
        else:
            after=llm.usage_snapshot()
            delta={k:after.get(k,0)-before.get(k,0) for k in ("calls","input_tokens","output_tokens","provider_ms")}
            if delta["calls"]:state["metadata"]["provider_usage"]=delta
            self.emit(stage,state["status"],state["detail"],state["metadata"],round((perf_counter_ns()-started)/1e6,3))
    def skip(self,stage,detail,metadata=None):
        self.emit(stage,"skipped",detail,metadata)
    def result(self):
        return {"kind":self.kind,"events":self.events,"elapsed_ms":round((perf_counter_ns()-self.started)/1e6,3)}
