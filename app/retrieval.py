"""Adaptive routing and bounded document-context coverage for RAG queries."""
from dataclasses import dataclass
import re
import json
from collections import defaultdict

MAX_CONTEXT_BYTES=36_000
MAX_CONTEXT_CHUNKS=36
# Broad questions require coverage across sections, not only semantic neighbors.
OVERVIEW=re.compile(
    r"\b(?:summari[sz]e|summary|overview|overall|career history|work history|employment history|"
    r"professional background|total (?:work |professional )?experience|years? of experience|"
    r"how (?:many|much) years?|compare (?:the |these )?(?:documents|files)|"
    r"(?:what(?:'s|s| is)|describe|explain) (?:my|the|this) (?:work |professional |career )?experience)\b",
    re.IGNORECASE
)

@dataclass(frozen=True)
class RetrievalPlan:
    mode: str
    reason: str

def byte_size(chunk):
    # Include section/metadata overhead and use encoded length, not chars.
    payload={"id":chunk.id,"doc_id":chunk.doc_id,"title":chunk.title,"section":chunk.section,
        "page":chunk.page,"text":chunk.text,"citation":36}
    # The context is JSON text within a JSON provider message; count escaped size.
    return len(json.dumps(json.dumps(payload,ensure_ascii=False),ensure_ascii=False).encode("utf-8"))+64

def choose_strategy(question,requested,chunks,private_only,is_live):
    if requested=="overview":
        return RetrievalPlan("overview","Document overview explicitly selected.")
    if requested=="focused":
        return RetrievalPlan("focused","Focused vector search explicitly selected.")
    if OVERVIEW.search(question):
        return RetrievalPlan("overview","Broad summary, experience, timeline or overview intent detected.")
    # For a small private document, one grounded model call over all the text
    # is cheaper and more complete than re-embedding it and thresholding hits.
    if is_live and private_only and chunks and len(chunks)<=MAX_CONTEXT_CHUNKS and sum(map(byte_size,chunks))<=MAX_CONTEXT_BYTES:
        return RetrievalPlan("overview","Selected private documents fit the bounded context; read their passages directly.")
    return RetrievalPlan("focused","Targeted question or larger corpus; use ranked vector retrieval.")

def chunk_order(c):
    suffix=c.id.rsplit("-",1)[-1]
    return (c.page or 0,int(suffix) if suffix.isdigit() else 0,c.id)

def cover(chunks,*,max_bytes=MAX_CONTEXT_BYTES,max_chunks=MAX_CONTEXT_CHUNKS):
    """Fair round-robin selection across documents, preserving source order.
    
    No scores are synthesized. If limits prevent full coverage, report exactly
    how many source chunks were included, not a claim of reading the whole doc.
    """
    by_doc=defaultdict(list)
    for chunk in chunks:by_doc[chunk.doc_id].append(chunk)
    for items in by_doc.values():items.sort(key=chunk_order)
    chosen=[];used=0
    rounds=max(map(len,by_doc.values()),default=0)
    for index in range(rounds):
        for items in by_doc.values():
            if index>=len(items):continue
            chunk=items[index]
            cost=byte_size(chunk)
            if len(chosen)<max_chunks and used+cost<=max_bytes:
                chosen.append(chunk);used+=cost
    order={doc_id:i for i,doc_id in enumerate(by_doc)}
    chosen.sort(key=lambda c:(order[c.doc_id],chunk_order(c)))
    chosen_ids={c.id for c in chosen}
    coverage=[{"title":items[0].title,"id":doc_id,"total_chunks":len(items),
               "included_chunks":sum(c.id in chosen_ids for c in items)} for doc_id,items in by_doc.items()]
    return chosen,{"total_chunks":len(chunks),"included_chunks":len(chosen),"omitted_chunks":len(chunks)-len(chosen),
        "complete_coverage":len(chosen)==len(chunks),"context_bytes":used,"max_context_bytes":max_bytes,"max_context_chunks":max_chunks,
        "document_coverage":coverage}
