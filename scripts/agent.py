# The running server as an agent's app uses it: what it advertises, a file written through a streamed call, reading progress,
# follow-ups after tool results, and a client that leaves in the middle of a call (PORT to change the port)
import http.client,json,os,time
P=int(os.environ.get("PORT","8190"))
T=lambda n,d,**p:{"type":"function","function":{"name":n,"description":d,"parameters":{"type":"object","properties":{k:{"type":t} for k,t in p.items()},"required":list(p)}}}
tools=[T("write","Create or overwrite a file",path="string",content="string"),T("bash","Run a command",command="string",timeout="integer"),T("read","Read a file",path="string")]
NOTE="\n\n<bolt_permission_state>Current app permission mode: bypass. Available tools: write, bash, read.</bolt_permission_state>"
def ask(msgs,leave=None,**k):
    m=[*msgs[:-1],{**msgs[-1],"content":msgs[-1]["content"]+NOTE}]
    c=http.client.HTTPConnection("127.0.0.1",P); t=time.time()
    c.request("POST","/v1/chat/completions",json.dumps({**dict(messages=m,tools=tools,stream=True,return_progress=True,temperature=0),**k}),{"Content-Type":"application/json"})
    r=c.getresponse(); o=dict(text="",think="",calls=[],progress=[],at=[])
    for l in r:
        if not l.startswith(b"data: {"): continue
        j=json.loads(l[6:]); assert "error" not in j,j
        if "prompt_progress" in j: o["progress"].append(j["prompt_progress"]); continue
        d=j["choices"][0]["delta"]; o["text"]+=d.get("content",""); o["think"]+=d.get("reasoning_content","")
        for x in d.get("tool_calls",[]):
            if "id" in x: o["calls"].append(dict(id=x["id"],type="function",function=dict(name=x["function"]["name"],arguments="")))
            o["calls"][x["index"]]["function"]["arguments"]+=x["function"]["arguments"]; o["at"].append(time.time()-t)
            if leave and len(o["at"])>leave: r.close(); c.close(); return o
        if j["choices"][0]["finish_reason"]: o["why"]=j["choices"][0]["finish_reason"]; o["timings"]=j["timings"]; o["usage"]=j["usage"]
    return o
def show(n,o):
    a=o["at"]; gap=max([y-x for x,y in zip(a,a[1:])],default=0)
    print(f"{n}: {o.get('why')}; thought {len(o['think'])} chars, text {ascii(o['text'][:80])}; calls {[(c['function']['name'],len(c['function']['arguments'])) for c in o['calls']]}, {len(a)} pieces, longest wait {gap:.2f} s; read {o['usage']['prompt_tokens']}, {o['timings']['cache_n']} kept; progress {[p['processed'] for p in o['progress']]}",flush=True)
c=http.client.HTTPConnection("127.0.0.1",P); c.request("GET","/v1/models"); print(c.getresponse().read().decode())
h=[{"role":"system","content":"You are a coding assistant. Use the tools to do the work. "+"Keep files tidy. "*600},{"role":"user","content":"Write a complete single-file HTML page of a pocket calculator to C:/tmp/calc.html, with CSS and JavaScript. Then stop."}]
o=ask(h,reasoning_effort="low",chat_template_kwargs={"enable_thinking":True}); show("write",o)
a=json.loads(o["calls"][0]["function"]["arguments"]); assert set(a)=={"path","content"} and "</html>" in a["content"] and o["why"]=="tool_calls" and len(o["at"])>50,a.keys()
assert "<tool_call" not in o["text"]+o["think"] and "<function" not in o["text"]+o["think"]
h+=[{"role":"assistant","content":o["text"],"reasoning_content":o["think"],"tool_calls":o["calls"]},{"role":"tool","tool_call_id":o["calls"][0]["id"],"content":"Wrote C:/tmp/calc.html."}]
p=ask(h,reasoning_effort="low"); show("after the result",p); assert p["timings"]["cache_n"]>1500
if not p["calls"]:
    h+=[{"role":"assistant","content":p["text"],"reasoning_content":p["think"]},{"role":"user","content":"Now read the file back, and at the same time list C:/tmp with bash, timeout 5."}]
    p=ask(h,reasoning_effort="low"); show("two calls",p); print("  ",[c["function"] for c in p["calls"]]); assert p["timings"]["cache_n"]>2500 and len({c["id"] for c in p["calls"]})==len(p["calls"])>0
ask(h[:2],leave=30,reasoning_effort="off"); t=time.time(); q=ask([{"role":"user","content":"Say hi."}],reasoning_effort="off"); print(f"answered {time.time()-t:.1f} s after a client left in the middle of a call"); assert time.time()-t<15
for e in ("none","low","high","xhigh"):
    o=ask([{"role":"user","content":"A bat and a ball cost $1.10 together. The bat costs $1 more than the ball. What does the ball cost? Answer in one line."}],reasoning_effort=e,tools=[]); print(f"{e}: thought {len(o['think'])} chars, answer {ascii(o['text'].strip()[:60])}"); assert o["text"].strip() and (e=="low" or (e=="none")==(not o["think"]))
print("all right")
