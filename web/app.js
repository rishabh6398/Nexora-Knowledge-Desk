const $=id=>document.getElementById(id);
let docs=[],selected=new Set(),busy=false,uploading=false;
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n}
const questions=[["▤","How much annual leave do employees receive?"],["◷","What is the P1 support response target?"],["◈","What is the data retention policy?"],["?","What is Nexora's office parking fee?"]];
for(const [icon,q] of questions){const b=el("button","sample");b.type="button";b.append(el("span","sample-symbol",icon),el("span","sample-text",q),el("span","sample-arrow","↗"));b.onclick=()=>{$("question").value=q;$("question").focus()};$("samples").append(b)}
function clearResults(){
 $("conversation").replaceChildren();$("sources").replaceChildren(el("div","empty-small","Ask a question to retrieve passages."));$("source-count").textContent="0";$("results").hidden=true;$("welcome").hidden=false;$("error").hidden=true
}
$("clear-history").onclick=()=>{if(!busy)clearResults()};
$("new-search").onclick=()=>{if(busy||uploading)return;clearResults();resetCredentialMode();$("question").value="";$("question").focus();window.scrollTo({top:0,behavior:"smooth"})};
function scope(){ $("scope").textContent=selected.size+" of "+docs.length+" documents selected";$("select-all").textContent=docs.length&&selected.size===docs.length?"Deselect all":"Select all"; $("doc-count").textContent=docs.length+" documents · "+docs.filter(d=>d.private).length+" private" }
$("select-all").onclick=()=>{selected=selected.size===docs.length?new Set():new Set(docs.map(d=>d.id));renderDocs()};
function showFile(){const f=$("file").files[0];$("file-label").textContent=f?f.name:"Choose or drop a file"}
$("file").addEventListener("change",showFile);
for(const ev of ["dragenter","dragover"])$("drop-zone").addEventListener(ev,e=>{e.preventDefault();$("drop-zone").classList.add("dragging")});
for(const ev of ["dragleave","drop"])$("drop-zone").addEventListener(ev,e=>{$("drop-zone").classList.remove("dragging")});
$("drop-zone").addEventListener("drop",e=>{e.preventDefault();if(e.dataTransfer.files.length){const transfer=new DataTransfer();transfer.items.add(e.dataTransfer.files[0]);$("file").files=transfer.files;showFile()}})

// The key stays in the masked field only until submission. No web storage,
// cookies, session IDs, logs, URL parameters, analytics or persistence.
function clearCredential(){ $("visitor-key").value="";$("key-consent").checked=false }
function showExecutionMode(){
 const own=$("execution-mode").value==="byok";
 $("key-panel").hidden=!own;
 $("execution-description").textContent=own?"One live request using your own project.":"No key needed. Try the offline demo.";
 $("mode").textContent=own?"BYOK · one-request key":"Offline demo · no key needed";
 $("mode").classList.toggle("live",own);
 if(!own)clearCredential();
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
  headers.Authorization="Bearer "+key;
  // Clear the secret and consent BEFORE starting the network request.
  clearCredential();
 }
 return headers;
}
function resetCredentialMode(){clearCredential();$("execution-mode").value="preview";showExecutionMode()}
function lockCredentialMode(locked){$("execution-mode").disabled=locked;$("visitor-key").disabled=locked;$("key-consent").disabled=locked;$("clear-key").disabled=locked}
async function load(){try{const r=await fetch("/api/health",{cache:"no-store"});if(!r.ok)throw Error();const health=await r.json();if(!health.byok_available)throw Error();showExecutionMode();await loadDocs()}catch{$("mode").textContent="Connection unavailable"}}
async function loadDocs(){
 const r=await fetch("/api/documents");if(!r.ok)throw Error("Cannot load documents.");
 const previous=new Set(docs.map(d=>d.id));docs=await r.json();const current=new Set(docs.map(d=>d.id));
 selected=new Set([...selected].filter(id=>current.has(id)));for(const d of docs)if(!previous.has(d.id))selected.add(d.id);renderDocs()
}
function renderDocs(){
 $("documents").replaceChildren();scope();
 for(const d of docs){const label=el("label","doc"),input=document.createElement("input");input.type="checkbox";input.checked=selected.has(d.id);input.onchange=()=>{if(input.checked)selected.add(d.id);else selected.delete(d.id);scope()};
 const title=el("div");title.append(el("b","",d.title),el("small","",d.chunks+" chunks"+(d.private?" · private":" · sample")));label.append(input,el("span","doc-icon","▤"),title);$("documents").append(label)}
}
function base64(file){return new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(",")[1]);r.onerror=reject;r.readAsDataURL(file)})}
$("upload-btn").onclick=async()=>{
 if(uploading||busy)return;
 const f=$("file").files[0];if(!f){$("upload-status").textContent="Choose a file first.";return}
 if(f.size>2*1024*1024){$("upload-status").textContent="File exceeds 2 MB.";return}
 if(!$("consent").checked){$("upload-status").textContent="Please acknowledge the sample-data and processing notice.";return}
 uploading=true;$("upload-btn").disabled=true;$("clear-btn").disabled=true;$("upload-status").classList.remove("error");$("upload-status").textContent="Parsing and indexing…";
 try{const r=await fetch("/api/documents",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({filename:f.name,content_base64:await base64(f),consent:true})});
 const d=await r.json();if(!r.ok)throw Error(typeof d.detail==="string"?d.detail:"Upload failed.");
 await loadDocs();selected.add(d.id);renderDocs();$("upload-status").textContent="Indexed "+d.chunks+" private chunks locally. Ask in either execution mode.";$("file").value="";showFile()
 }catch(e){$("upload-status").classList.add("error");$("upload-status").textContent=e.message}finally{uploading=false;$("upload-btn").disabled=false;$("clear-btn").disabled=false}
};
$("clear-btn").onclick=async()=>{
 if(uploading||busy)return;
 try{const r=await fetch("/api/documents/session",{method:"DELETE"});if(!r.ok)throw Error("Could not clear uploads.");await loadDocs();
 clearResults();$("upload-status").classList.remove("error");$("upload-status").textContent="Your private documents have been cleared."
 }catch(e){$("upload-status").textContent=e.message}
};
$("ask-form").onsubmit=async e=>{
 e.preventDefault();if(busy||uploading)return;const q=$("question").value.trim();if(!q)return;$("error").hidden=true;
 if(selected.size===0){$("error").hidden=false;$("error").textContent="Select at least one document.";return}
 let headers;try{headers=runCredentials()}catch(e){$("error").textContent=e.message;$("error").hidden=false;return}
 const own=headers["X-Nexora-Mode"]==="byok";lockCredentialMode(true);busy=true;$("ask-btn").disabled=true;$("clear-btn").disabled=true;$("upload-btn").disabled=true;$("ask-btn").textContent="Retrieving & answering…";
 try{const r=await fetch("/api/ask",{method:"POST",headers,cache:"no-store",body:JSON.stringify({question:q,doc_ids:[...selected],top_k:Number($("top-k").value),consent:own})});delete headers.Authorization;const d=await r.json();
 if(!r.ok)throw Error(typeof d.detail==="string"?d.detail:"Search failed.");render(d);$("question").value=""
 }catch(e){$("error").textContent=e.message;$("error").hidden=false;if(e.message.includes("expired"))await loadDocs().catch(()=>{})}
 finally{delete headers.Authorization;lockCredentialMode(false);busy=false;$("ask-btn").disabled=false;$("clear-btn").disabled=false;$("upload-btn").disabled=false;$("ask-btn").textContent="Ask Knowledge Desk →"}
};
function render(d){
 $("welcome").hidden=true;$("results").hidden=false;
 const turn=el("article","turn"),answer=el("div","answer");
 // Only render text. Citations are buttons scoped to this response's source list.
 for(const token of d.answer.split(/(\[\d+\])/g)){
  const n=token.match(/^\[(\d+)\]$/),source=n&&d.sources.find(s=>s.citation===Number(n[1]));
  if(source){const b=el("button","citation-link",token);b.type="button";b.onclick=()=>{showSources(d.sources);const target=document.getElementById("source-"+source.citation);target?.focus({preventScroll:true});target?.scrollIntoView({behavior:"smooth",block:"center"})};answer.append(b)}
  else answer.append(document.createTextNode(token));
 }
 turn.append(el("div","question",d.question),answer);const foot=el("div","turn-footer");
 foot.append(el("span","answer-status"+(d.status==="answered"?"":" unanswered"),d.status.replaceAll("_"," ")),el("span","", " · "+d.sources.length+" passages · "+(d.answer_mode==="openai"?(d.credential_mode==="byok"?"Live AI · BYOK":"Live AI"):"Offline preview")+" · "+(d.usage?.calls||0)+" model calls · "+(d.usage?.input_tokens||0)+" input / "+(d.usage?.output_tokens||0)+" output tokens · "+(d.elapsed_ms/1000).toFixed(2)+"s"));
 turn.append(foot);$("conversation").append(turn);while($("conversation").children.length>10)$("conversation").firstElementChild.remove();showSources(d.sources)
}
function showSources(sources){
 $("sources").replaceChildren();$("source-count").textContent=sources.length;if(!sources.length)$("sources").append(el("div","empty-small","No supporting passages returned."));
 for(const s of sources){const item=el("article","source"),head=el("div","source-head"),title=el("div");item.id="source-"+s.citation;item.tabIndex=-1;
 title.append(el("b","",s.title),el("small","",s.section+(s.page?" · page "+s.page:"")));head.append(el("span","citation-number",s.citation),title);
 const score=el("div","score");score.append(el("span","","Cosine similarity"),el("span","",s.score.toFixed(3)));const bar=el("div","bar"),fill=el("i");fill.style.width=Math.max(0,Math.min(100,s.score*100))+"%";bar.append(fill);item.append(head,el("p","",s.text),score,bar);$("sources").append(item)}
}
load();
