# the running server: follow-ups, code, thinking, a tool call, a stop string (PORT to change the port)
import json,urllib.request,sys,time
import os
U="http://127.0.0.1:%s/v1/chat/completions"%os.environ.get("PORT","8190")
def ask(msgs,**k):
    r=urllib.request.Request(U,json.dumps(dict(messages=msgs,**k)).encode(),{"Content-Type":"application/json"})
    d=json.load(urllib.request.urlopen(r)); m=d["choices"][0]["message"]; t=d["timings"]; u=d["usage"]
    print("-->",ascii(m.get("content"))[:700]); 
    if m.get("reasoning_content"): print("   thought",len(m["reasoning_content"]),"chars:",ascii(m["reasoning_content"])[:150])
    if m.get("tool_calls"): print("   calls",m["tool_calls"])
    print(f"   {d['choices'][0]['finish_reason']}; read {u['prompt_tokens']} ({u['prompt_tokens_details']['cached_tokens']} cached) {t['prompt_per_second']}/s; wrote {u['completion_tokens']} {t['predicted_per_second']}/s; drafts {t['draft_n_accepted']}/{t['draft_n']}",flush=True)
    return m
if __name__=="__main__":
    h=[{"role":"user","content":"What is the capital of Australia, and why isn't it Sydney? Two sentences."}]
    m=ask(h,reasoning_effort="off",temperature=0); h+=[m,{"role":"user","content":"And its population, roughly?"}]
    m=ask(h,reasoning_effort="off",temperature=0); h+=[m,{"role":"user","content":"Now write a Python function that checks whether a string is a palindrome, ignoring case and punctuation, with three tests."}]
    ask(h,reasoning_effort="off",temperature=0)
    ask([{"role":"user","content":"A bat and a ball cost $1.10 together. The bat costs $1 more than the ball. What does the ball cost?"}],seed=1)
    tools=[{"type":"function","function":{"name":"get_weather","description":"Weather now","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]
    ask([{"role":"user","content":"What's the weather in Paris for the next 3 days?"}],tools=tools,reasoning_effort="low",seed=2)
    ask([{"role":"user","content":"Count from 1 to 20."}],stop=["7"],reasoning_effort="off")
