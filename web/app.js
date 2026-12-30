const $=id=>document.getElementById(id);
const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n};
let docs=[],selected=new Set(),busy=false,uploading=false,activeTrace="query";
const stages={
 query:[
  ["guardrails","Input guardrails","Validate question and credentials","Check length, unexpected control characters and obvious credential tokens before any provider request."],
  ["scope","Document scope","Resolve selected corpus","Verify the selected document IDs belong to the current workspace. Only those documents may be searched."],
  ["document_index","Document index","Choose index or direct text","Focused live mode embeds selected chunks; document context mode bypasses embeddings and reads selected passages directly."],
  ["query_embedding","Query embedding","Encode the question","Generate a normalized vector in the same embedding space as the document index."],
  ["retrieval","Evidence retrieval","Vectors or document coverage","Focused mode ranks vector candidates. Document overview reads the selected text without an artificial similarity cutoff."],
  ["filter","Evidence filter","Relevance or context budget","Focused search applies relevance heuristics and top-K; live low-score candidates may be reviewed by the grounded model. Document coverage applies a bounded text budget."],
  ["context","Context assembly","Build cited evidence","Number the selected passages, assemble the question and supporting evidence for the answer."],
  ["answer","Answer generation","LLM or extractive preview","Live mode requests structured answer generation; offline mode quotes the best evidence without an LLM."],
  ["review","Evidence review","Prune irrelevant claims and citations","A separate live model call reviews claim relevance and support. The server checks quoted evidence against the cited passages. Offline mode skips this stage."],
  ["citations","Citation validation","Validate numbered references","Validate cited answer blocks against available evidence and render citation markers on the server. This is structural validation, not factual entailment."],
  ["response","Final response","Return answer and sources","Package the actual result, citations, provider usage and execution trace."]
 ],
 ingestion:[
  ["parse","Document parsing","Extract source text","Parse the uploaded file in a restricted subprocess and measure text extraction."],
  ["chunk","Chunking","Section-aware passages","Split extracted text by headings and bounded word windows, retaining page and section metadata."],
  ["embedding","Local embeddings","Encode document chunks","Generate normalized hashed word/bigram vectors. Uploads do not make provider calls."],
  ["index","Private index","Upsert into session memory","Index the new vectors in this private workspace, or reuse an identical document."]
 ]
};
const states={query:newTrace(),ingestion:newTrace()};
function newTrace(){return {events:[],status:"idle",selected:null,pinned:false,elapsed:null,calls:null}}
const stageStatus={running:"Running",done:"Done",blocked:"Blocked",skipped:"Skipped",error:"Failed",ready:"Ready",notrun:"Not run"};
const terminal=s=>["done","blocked","skipped","error"].includes(s);
function timeText(ms){return typeof ms==="number"?(ms>=1000?(ms/1000).toFixed(2)+" s":(ms<.01?"< 0.01":ms.toFixed(ms<10?2:1))+" ms"):"—"}
function pretty(name){return name.replaceAll("_"," ").replace(/^./,x=>x.toUpperCase())}
function stageTitle(id,kind=activeTrace){return stages[kind].find(s=>s[0]===id)?.[1]||pretty(id)}
function latest(kind,id){return [...states[kind].events].reverse().find(e=>e.stage===id)}
function chooseTrace(kind){activeTrace=kind;$("query-tab").setAttribute("aria-pressed",kind==="query");$("ingest-tab").setAttribute("aria-pressed",kind==="ingestion");renderTrace()}
$("query-tab").onclick=()=>chooseTrace("query");$("ingest-tab").onclick=()=>chooseTrace("ingestion");
function beginTrace(kind){states[kind]=newTrace();states[kind].status="running";chooseTrace(kind)}
function appendEvent(kind,event){
 const st=states[kind];st.events.push(event);st.elapsed=event.elapsed_ms;
 if(!st.pinned)st.selected=event.stage;
 if(activeTrace===kind)renderTrace()
}
function applyTrace(kind,trace,status="complete",usage){
 const st=states[kind];st.events=trace?.events||st.events;st.elapsed=trace?.elapsed_ms??st.elapsed;st.status=status;
 st.calls=usage?.calls??st.calls;
 if(!st.pinned)st.selected=st.events.at(-1)?.stage||null;
 if(activeTrace===kind)renderTrace()
}
function finishError(kind){states[kind].status="error";if(activeTrace===kind)renderTrace()}
function renderTrace(){
 const kind=activeTrace,st=states[kind],items=stages[kind];
 const events=st.events,completed=items.filter(([id])=>terminal(latest(kind,id)?.status)).length;
 const calls=st.calls??events.reduce((n,e)=>n+(e.metadata?.provider_usage?.calls||0),0);
 const label=st.status==="idle"?(kind==="query"?"Awaiting query":"Awaiting upload"):st.status==="running"?(kind==="query"?"Executing query":"Indexing document"):st.status==="error"?"Run interrupted":"Run complete";
 $("trace-state").textContent=label;$("trace-state").className="trace-state "+st.status;
 $("trace-events").textContent=events.length+" events";$("trace-stages").textContent=completed+" / "+items.length;
 $("trace-time").textContent=timeText(st.elapsed);$("trace-calls").textContent=st.status==="idle"?"—":calls;
 const pipeline=$("pipeline"),focusId=document.activeElement?.dataset?.stage;pipeline.replaceChildren();
 items.forEach(([id,title,subtitle],index)=>{
  const event=latest(kind,id),status=event?.status||(["complete","error"].includes(st.status)?"notrun":"ready");
  const b=el("button","stage "+status);b.type="button";b.dataset.stage=id;b.setAttribute("aria-pressed",String(st.selected===id));
  const number=el("span","stage-number",status==="done"?"✓":status==="error"?"!":status==="blocked"?"!":status==="skipped"?"–":String(index+1).padStart(2,"0"));
  const text=el("span","stage-label");text.append(el("b","",title),el("small","",subtitle));
  const right=el("span","stage-right");right.append(el("span","stage-status "+status,stageStatus[status]),el("span","stage-time",timeText(event?.duration_ms)));
  b.append(number,text,right);b.onclick=()=>{st.selected=id;st.pinned=true;renderTrace();$("stage-detail").scrollIntoView({behavior:"smooth",block:"nearest"})};pipeline.append(b)
 });
 if(focusId)pipeline.querySelector('[data-stage="'+focusId+'"]')?.focus({preventScroll:true});
 const chosen=items.find(s=>s[0]===st.selected);
 if(chosen)renderDetail(chosen,latest(kind,chosen[0]));
 else{
  $("detail-title").textContent=kind==="query"?"Inspect a query":"Inspect document ingestion";
  $("detail-status").className="stage-status";$("detail-status").textContent="Ready";
  $("detail-description").textContent=kind==="query"?"Run a search to see real stage events. Choose a stage to inspect its actual metadata.":"Upload a non-confidential document. Measured parsing, chunking, embedding and indexing details appear when the upload completes. Sample documents were indexed at service startup.";
  $("detail-metadata").replaceChildren()
 }
 $("log-count").textContent=events.length;
 const log=$("event-log");log.replaceChildren();
 if(!events.length)log.append(el("p","muted","No execution events yet."));
 else for(const e of events){const row=el("div","log-line");row.append(el("time","",timeText(e.elapsed_ms)),el("span","",stageTitle(e.stage,kind)+" · "+stageStatus[e.status]),el("span","stage-status "+e.status,e.status==="running"?"Start":timeText(e.duration_ms)));log.append(row)}
}
function renderDetail(stage,event){
 $("detail-title").textContent=stage[1];$("detail-description").textContent=event?.detail||stage[3];
 const status=event?.status||"ready";$("detail-status").className="stage-status "+status;$("detail-status").textContent=stageStatus[status];
 const container=$("detail-metadata");container.replaceChildren();
 if(!event)return;
 const rows=el("dl","metadata");
 const add=(key,value)=>{const r=el("div","metric-row");r.append(el("dt","",key),el("dd","",typeof value==="boolean"?(value?"Yes":"No"):String(value??"—")));rows.append(r)};
 if(event.duration_ms!==null&&event.duration_ms!==undefined)add("Stage duration",timeText(event.duration_ms));add("Elapsed in run",timeText(event.elapsed_ms));
 const deferred=[];
 for(const [name,val] of Object.entries(event.metadata||{})){if(val!==null&&typeof val==="object")deferred.push([name,val]);else add(pretty(name),val)}
 container.append(rows);
 for(const [name,val] of deferred){
  const block=el("section","metadata-block");block.append(el("h4","",pretty(name)));
  if(name==="checks"){
   const list=el("div","checks-list");for(const [key,pass] of Object.entries(val)){const row=el("div","check-row");row.append(el("span","check-result"+(pass?"":" fail"),pass?"✓":"!"),el("span","",pretty(key)));list.append(row)}block.append(list)
  }else if(name==="candidates"||name==="selected_documents"||name==="passages"||name==="document_coverage"){
   const list=el("div","candidate-list");
   if(!val.length)list.append(el("p","muted","No records."));
   for(const item of val){const card=el("div","candidate"),head=el("div","candidate-top");head.append(el("b","",(item.rank?"#"+item.rank+" · ":"")+(item.title||item.section||item.id||"Passage")));
    if(typeof item.similarity==="number")head.append(el("span","candidate-score",item.similarity.toFixed(4)));
    card.append(head);
    const pieces=[item.title&&item.section?item.section:null,item.page?"page "+item.page:null,typeof item.chunks==="number"?item.chunks+" chunks":null,typeof item.words==="number"?item.words+" words":null,typeof item.characters==="number"?item.characters+" chars":null,typeof item.included_chunks==="number"?item.included_chunks+" / "+item.total_chunks+" chunks covered":null,typeof item.term_overlap==="number"?item.term_overlap+" matching terms":null,item.id].filter(Boolean);
    if(pieces.length)card.append(el("small","",pieces.join(" · ")));
    if(item.decision)card.append(el("span","decision"+(item.decision==="Selected"?" selected":""),item.decision));
    if(typeof item.similarity==="number"){const bar=el("div","bar"),fill=el("i");fill.style.width=Math.max(0,Math.min(100,item.similarity*100))+"%";bar.append(fill);card.append(bar)}
    list.append(card)
   }
   block.append(list)
  }else if(Array.isArray(val)){const list=el("ul","list-value");for(const item of val)list.append(el("li","",String(item)));if(!val.length)list.append(el("li","","None"));block.append(list)
  }else{const sub=el("dl","metadata");for(const [key,value] of Object.entries(val)){const row=el("div","metric-row");row.append(el("dt","",pretty(key)),el("dd","",String(value)));sub.append(row)}block.append(sub)}
  container.append(block)
 }
}
const questions=[["▤","How much annual leave do employees receive?"],["◷","What is the P1 support response target?"],["◈","What is the data retention policy?"],["?","What is Nexora's office parking fee?"]];
for(const [icon,q] of questions){const b=el("button","sample");b.type="button";b.append(el("span","sample-symbol",icon),el("span","sample-text",q),el("span","sample-arrow","↗"));b.onclick=()=>{$("question").value=q;$("question").focus()};$("samples").append(b)}
let currentSources=[];
function clearResults(){
 currentSources=[];$("source-tabs").hidden=true;
 $("conversation").replaceChildren();$("sources").replaceChildren(el("div","empty-small","Ask a question to retrieve passages."));$("source-count").textContent="0";$("results").hidden=true;$("welcome").hidden=false;$("error").hidden=true;
 states.query=newTrace();chooseTrace("query")
}
$("clear-history").onclick=()=>{if(!busy&&!uploading)clearResults()};
$("new-search").onclick=()=>{if(busy||uploading)return;clearResults();resetCredentialMode();$("question").value="";$("question").focus();window.scrollTo({top:0,behavior:"smooth"})};
function scope(){
 const selectedDocs=docs.filter(d=>selected.has(d.id));
 $("scope").textContent=selected.size+" of "+docs.length+" selected";$("selected-docs").textContent=selected.size;$("selected-chunks").textContent=selectedDocs.reduce((n,d)=>n+d.chunks,0);
 $("select-all").textContent=docs.length&&selected.size===docs.length?"Deselect all":"Select all";$("doc-count").textContent=docs.length+" documents · "+docs.filter(d=>d.private).length+" private"
}
$("select-all").onclick=()=>{if(busy||uploading)return;selected=selected.size===docs.length?new Set():new Set(docs.map(d=>d.id));renderDocs()};
function showFile(){const f=$("file").files[0];$("file-label").textContent=f?f.name:"Choose or drop a file"}
$("file").addEventListener("change",showFile);
for(const ev of ["dragenter","dragover"])$("drop-zone").addEventListener(ev,e=>{e.preventDefault();$("drop-zone").classList.add("dragging")});
for(const ev of ["dragleave","drop"])$("drop-zone").addEventListener(ev,e=>{$("drop-zone").classList.remove("dragging")});
$("drop-zone").addEventListener("drop",e=>{e.preventDefault();if(!busy&&!uploading&&e.dataTransfer.files.length){const transfer=new DataTransfer();transfer.items.add(e.dataTransfer.files[0]);$("file").files=transfer.files;showFile()}});
function clearCredential(){ $("visitor-key").value="";$("key-consent").checked=false }
function showExecutionMode(){
 const own=$("execution-mode").value==="byok";
 $("key-panel").hidden=!own;$("execution-description").textContent=own?"Live generation and evidence review using your own project.":"No key needed. Uses local vectors and extractive answers.";
 $("mode").textContent=own?"BYOK · one-request key":"Offline demo · no key needed";$("mode").classList.toggle("live",own);
 $("scope-mode").textContent=own?"Semantic retrieval on live run":"Local retrieval";if(!own)clearCredential();
}
$("execution-mode").onchange=showExecutionMode;
$("clear-key").onclick=()=>{clearCredential();$("visitor-key").focus()};
window.addEventListener("pagehide",clearCredential);
function runCredentials(){
 const headers={"Content-Type":"application/json","X-Nexora-Mode":$("execution-mode").value};
 if($("execution-mode").value==="byok"){
  if(!$("key-consent").checked)throw Error("Confirm the processing and billing notice before running live AI.");
  const key=$("visitor-key").value.trim();
  if(!/^sk-[A-Za-z0-9_-]{18,500}$/i.test(key))throw Error("Enter an OpenAI API project key in the masked field.");
  headers.Authorization="Bearer "+key;clearCredential()
 }
 return headers
}
function showStrategy(){
 const value=$("retrieval-strategy").value;
 $("strategy-description").textContent=value==="overview"?"Read the selected documents directly, within a bounded context budget. Top K is not used for live overview.":value==="focused"?"Rank passages by similarity and select the top K.":"Auto uses direct document context for overview questions or small private files in live mode; otherwise it ranks vectors.";
 $("top-k").disabled=busy||uploading||value==="overview";
}
$("retrieval-strategy").onchange=showStrategy;
function resetCredentialMode(){clearCredential();$("execution-mode").value="preview";$("retrieval-strategy").value="auto";showExecutionMode();showStrategy()}
function lockControls(locked){
 for(const id of ["execution-mode","visitor-key","key-consent","clear-key","ask-btn","upload-btn","clear-btn","select-all","file","consent","top-k","retrieval-strategy","new-search","clear-history"])$(id).disabled=locked;
 for(const input of $("documents").querySelectorAll("input"))input.disabled=locked; if(!locked)showStrategy()
}
async function load(){try{const r=await fetch("/api/health",{cache:"no-store"});if(!r.ok)throw Error();const health=await r.json();if(!health.byok_available||!health.pipeline_streaming||!health.adaptive_retrieval)throw Error();showExecutionMode();showStrategy();await loadDocs()}catch{$("mode").textContent="Connection unavailable"}}
async function loadDocs(){
 const r=await fetch("/api/documents",{cache:"no-store"});if(!r.ok)throw Error("Cannot load documents.");
 const previous=new Set(docs.map(d=>d.id));docs=await r.json();const current=new Set(docs.map(d=>d.id));
 selected=new Set([...selected].filter(id=>current.has(id)));
 if(!previous.size){const personal=docs.filter(d=>d.private);selected=new Set((personal.length?personal:docs).map(d=>d.id))}
 renderDocs()
}
function renderDocs(){
 $("documents").replaceChildren();scope();
 for(const d of docs){const label=el("label","doc"),input=document.createElement("input");input.type="checkbox";input.checked=selected.has(d.id);input.disabled=busy||uploading;input.onchange=()=>{if(input.checked)selected.add(d.id);else selected.delete(d.id);scope()};
 const title=el("div");title.append(el("b","",d.title),el("small","",d.chunks+" chunks"+(d.private?" · private":" · sample")));label.append(input,el("span","doc-icon","▤"),title);$("documents").append(label)}
}
function base64(file){return new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(",")[1]);r.onerror=reject;r.readAsDataURL(file)})}
$("upload-btn").onclick=async()=>{
 if(uploading||busy)return;
 const f=$("file").files[0];if(!f){$("upload-status").textContent="Choose a file first.";return}
 if(f.size>2*1024*1024){$("upload-status").textContent="File exceeds 2 MB.";return}
 if(!$("consent").checked){$("upload-status").textContent="Please acknowledge the sample-data and processing notice.";return}
 uploading=true;lockControls(true);beginTrace("ingestion");$("upload-status").classList.remove("error");$("upload-status").textContent="Parsing and indexing…";
 try{
  const r=await fetch("/api/documents",{method:"POST",headers:{"Content-Type":"application/json"},cache:"no-store",body:JSON.stringify({filename:f.name,content_base64:await base64(f),consent:true})});
  const d=await r.json();if(!r.ok){if(d.trace)applyTrace("ingestion",d.trace,"error");throw Error(typeof d.detail==="string"?d.detail:"Upload failed.")}
  applyTrace("ingestion",d.trace,"complete",d.usage);await loadDocs();selected=new Set([d.id]);$("retrieval-strategy").value="auto";showStrategy();renderDocs();$("upload-status").textContent="Indexed "+d.chunks+" private chunks. This document is now the only selected source. You can add other documents manually."; $("file").value="";showFile();$("consent").checked=false
 }catch(e){finishError("ingestion");$("upload-status").classList.add("error");$("upload-status").textContent=e.message}
 finally{uploading=false;lockControls(false)}
};
$("clear-btn").onclick=async()=>{
 if(uploading||busy)return;
 try{const r=await fetch("/api/documents/session",{method:"DELETE",cache:"no-store"});if(!r.ok)throw Error("Could not clear uploads.");await loadDocs();selected=new Set(docs.filter(d=>!d.private).map(d=>d.id));renderDocs();
 states.ingestion=newTrace();clearResults();$("upload-status").classList.remove("error");$("upload-status").textContent="Your private documents have been cleared."
 }catch(e){$("upload-status").textContent=e.message}
};
$("ask-form").onsubmit=async e=>{
 e.preventDefault();if(busy||uploading)return;const q=$("question").value.trim();if(!q)return;$("error").hidden=true;
 if(selected.size===0){$("error").hidden=false;$("error").textContent="Select at least one document.";return}
 let headers;try{headers=runCredentials()}catch(e){$("error").textContent=e.message;$("error").hidden=false;return}
 const own=headers["X-Nexora-Mode"]==="byok";busy=true;lockControls(true);beginTrace("query");$("ask-btn").textContent="Running RAG pipeline…";
 try{
  const r=await fetch("/api/ask/stream",{method:"POST",headers,cache:"no-store",body:JSON.stringify({question:q,doc_ids:[...selected],top_k:Number($("top-k").value),strategy:$("retrieval-strategy").value,consent:own})});
  delete headers.Authorization;
  if(!r.ok){const d=await r.json();throw Error(typeof d.detail==="string"?d.detail:"Search failed.")}
  let buffer="",gotResult=false;const reader=r.body.getReader(),decoder=new TextDecoder();
  function consume(line){
   if(!line.trim())return;
   const item=JSON.parse(line);
   if(item.type==="stage")appendEvent("query",item);
   else if(item.type==="error")throw Error(item.detail);
   else if(item.type==="result"){gotResult=true;applyTrace("query",item.data.trace,"complete",item.data.usage);render(item.data);$("question").value=""}
  }
  try{while(true){const {done,value}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});let i;while((i=buffer.indexOf("\n"))>=0){consume(buffer.slice(0,i));buffer=buffer.slice(i+1)}}buffer+=decoder.decode();if(buffer.trim())consume(buffer)}finally{if(!gotResult)await reader.cancel().catch(()=>{});reader.releaseLock()}
  if(!gotResult)throw Error("The execution stream ended before a final result. Please retry.")
 }catch(e){finishError("query");$("error").textContent=e.message;$("error").hidden=false;if(e.message.includes("expired"))await loadDocs().catch(()=>{})}
 finally{delete headers.Authorization;busy=false;lockControls(false);$("ask-btn").textContent="Run RAG search →"}
};
function render(d){
 $("welcome").hidden=true;$("results").hidden=false;
 const turn=el("article","turn"),answer=el("div","answer");
 for(const token of d.answer.split(/(\[\d+\])/g)){
  const n=token.match(/^\[(\d+)\]$/),source=n&&d.sources.find(s=>s.citation===Number(n[1])&&s.cited);
  if(source){const b=el("button","citation-link",token);b.type="button";b.onclick=()=>{showSources(d.sources);const target=document.getElementById("source-"+source.citation);target?.focus({preventScroll:true});target?.scrollIntoView({behavior:"smooth",block:"center"})};answer.append(b)}
  else answer.append(document.createTextNode(token));
 }
 turn.append(el("div","question",d.question),answer);const foot=el("div","turn-footer"),metrics=el("div","turn-metrics");
 metrics.append(el("span","answer-status"+(d.status==="answered"?"":" unanswered"),d.status.replaceAll("_"," ")),el("span","",d.sources.filter(s=>s.cited).length+" cited / "+d.sources.length+" retrieved · "+(d.retrieval_strategy==="overview"?"Document context":"Focused search")+" · "+(d.answer_mode==="openai"?(d.credential_mode==="byok"?"Live AI · BYOK":"Live AI"):"Offline preview")+" · "+(d.usage?.calls||0)+" calls · "+timeText(d.elapsed_ms)));
 if(d.citation_review==="partial")metrics.append(el("span","context-coverage-note partial","Some claims withheld by evidence review"));
 if(d.document_coverage){const coverage=d.document_coverage;metrics.append(el("span","context-coverage-note"+(coverage.complete_coverage?"":" partial"),coverage.included_chunks+" / "+coverage.total_chunks+" chunks covered"+(coverage.complete_coverage?"":" · partial context")))}
 const inspect=el("button","text-button","Inspect run ↗");inspect.type="button";inspect.onclick=()=>{if(busy||uploading)return;states.query=newTrace();applyTrace("query",d.trace,"complete",d.usage);chooseTrace("query");showSources(d.sources);if(innerWidth<=1000)$("inspector").scrollIntoView({behavior:"smooth",block:"start"})};
 foot.append(metrics,inspect);turn.append(foot);$("conversation").prepend(turn);while($("conversation").children.length>5)$("conversation").lastElementChild.remove();showSources(d.sources)
}
$("cited-tab").onclick=()=>showSources(currentSources,"cited");
$("all-sources-tab").onclick=()=>showSources(currentSources,"all");
function showSources(sources,mode="cited"){
 currentSources=sources;
 const cited=sources.filter(s=>s.cited),visible=mode==="cited"?cited:sources;
 $("source-tabs").hidden=!sources.length;
 $("cited-tab").textContent="Cited ("+cited.length+")";
 $("all-sources-tab").textContent="All retrieved ("+sources.length+")";
 $("cited-tab").setAttribute("aria-pressed",String(mode==="cited"));
 $("all-sources-tab").setAttribute("aria-pressed",String(mode==="all"));
 $("sources").replaceChildren();$("source-count").textContent=cited.length;
 if(!visible.length)$("sources").append(el("div","empty-small",sources.length?"No citations were published. Inspect all retrieved passages.":"No supporting passages returned."));
 for(const s of visible){const item=el("article","source"),head=el("div","source-head"),title=el("div");item.id="source-"+s.citation;item.tabIndex=-1;
 title.append(el("b","",s.title),el("small","",s.section+(s.page?" · page "+s.page:"")));head.append(el("span",s.cited?"citation-number":"candidate-number",s.cited?s.citation:"#"+s.citation),title);
 if(!s.cited)head.append(el("span","source-unused","Not cited"));
 item.append(head);
 if(s.supporting_quotes?.length){const evidence=el("div","supporting-evidence");evidence.append(el("small","","Supporting excerpt · matched to source"));for(const quote of s.supporting_quotes)evidence.append(el("blockquote","",quote));item.append(evidence)}
 const passage=el("details","full-passage");passage.append(el("summary","",s.supporting_quotes?.length?"View full passage":"View passage"),el("p","",s.text));passage.open=!s.supporting_quotes?.length;item.append(passage);
 const score=el("div","score");
 if(typeof s.score==="number"){score.append(el("span","","Cosine similarity"),el("span","",s.score.toFixed(4)));const bar=el("div","bar"),fill=el("i");fill.style.width=Math.max(0,Math.min(100,s.score*100))+"%";bar.append(fill);item.append(score,bar)}
 else{score.append(el("span","","Document context · no similarity score"));item.append(score)}
 $("sources").append(item)}
}
renderTrace();load();
