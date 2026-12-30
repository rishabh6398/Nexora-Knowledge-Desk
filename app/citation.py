"""Structured grounded answers with server-owned, validated citation rendering."""
from dataclasses import dataclass, field
import re
from . import llm

# Models are instructed not to write inline citation markers. If they do anyway,
# only strip recognized numeric markers after checking them against the block's
# declared references. Never infer, expand or attach a reference we didn't get.
INLINE = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")

def answer_schema(available):
    ids=sorted(available)
    return llm.object_schema({
        "status":{"type":"string","enum":["answered","insufficient_evidence"]},
        "claims":{"type":"array","items":llm.object_schema({
            "text":{"type":"string"},
            "citations":{"type":"array","items":{"type":"integer","enum":ids}}
        })}
    })

@dataclass
class Validation:
    status: str
    answer: str
    metadata: dict
    valid: bool
    claims: list[dict] = field(default_factory=list)

def validate(parsed,available,*,normalize_inline=True):
    """Check structure and reference membership; do not claim factual entailment."""
    valid_ids=set(available)
    status=parsed.get("status") if isinstance(parsed,dict) else None
    claims=parsed.get("claims") if isinstance(parsed,dict) else None
    is_list=isinstance(claims,list)
    note="Structural citation checks, not factual entailment or accuracy."
    meta={"available_citations":sorted(valid_ids),"referenced_citations":[],"declared_citations":[],
          "validated_blocks":0,"normalized_inline_markers":0,"note":note}
    if status=="insufficient_evidence":
        # An explicit abstention has no claims, and should not fail a
        # citation-present check. It is a successful validation of no answer.
        checks={"explicit_abstention":True,"no_unsupported_claims":is_list and not claims}
        meta["checks"]=checks
        if all(checks.values()):
            return Validation("insufficient_evidence","The retrieved passages do not contain enough information to answer this question. Review the source excerpts or upload a relevant document.",meta,True)
        return Validation("needs_review","The model returned an invalid evidence response. Review retrieved excerpts.",meta,False)
    shape_ok=is_list and 0<len(claims)<=12 and all(isinstance(block,dict) for block in claims)
    checks={"answered_status":status=="answered","valid_claim_blocks":shape_ok,
            "answer_text":shape_ok,"references_present":shape_ok,"all_references_in_context":shape_ok,
            "inline_references_consistent":shape_ok,"no_obvious_credential":shape_ok}
    rendered=[];cleaned=[];declared=set();normalized=0
    if shape_ok:
        for block in claims:
            raw=block.get("text")
            refs=block.get("citations")
            has_text=isinstance(raw,str) and bool(raw.strip()) and len(raw)<=8000
            typed=isinstance(refs,list) and all(type(i) is int for i in refs)
            refs_ok=typed and bool(refs) and set(refs)<=valid_ids
            checks["answer_text"] &= has_text
            checks["references_present"] &= typed and bool(refs)
            checks["all_references_in_context"] &= refs_ok
            checks["no_obvious_credential"] &= has_text and not llm.contains_credential(raw)
            if typed:declared.update(refs)
            if not has_text or not refs_ok:continue
            text=raw.strip()
            if normalize_inline:
                matches=list(INLINE.finditer(text))
                inline_ids={int(n) for m in matches for n in re.findall(r"\d+",m.group(1))}
                consistent=inline_ids<=set(refs)
                checks["inline_references_consistent"] &= consistent
                if consistent and matches:
                    text=INLINE.sub("",text)
                    # Only tidy whitespace introduced by removing markers.
                    text=re.sub(r" +([.,;:!?])",r"\1",text)
                    text=re.sub(r" {2,}"," ",text).strip()
                    normalized+=len(matches)
                if not text:checks["answer_text"]=False
            # All markers come from the validated structured reference list,
            # not from the model's prose or from retrieval order by itself.
            cleaned.append({"text":text,"citations":list(dict.fromkeys(refs))})
            rendered.append(text+" "+" ".join(f"[{ref}]" for ref in dict.fromkeys(refs)))
    meta.update(checks=checks,declared_citations=sorted(declared),normalized_inline_markers=normalized)
    if all(checks.values()):
        meta.update(referenced_citations=sorted(declared),validated_blocks=len(rendered))
        return Validation("answered","\n\n".join(rendered),meta,True,cleaned)
    return Validation("needs_review","Model citation validation failed. Review retrieved excerpts.",meta,False)
