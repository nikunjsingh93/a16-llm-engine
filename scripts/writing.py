# writing speed over ordinary chat prompts, greedy and sampled (quick: greedy only)
import sys; import api as t,json,urllib.request
P=["Explain how a suspension bridge carries load, for a curious teenager.","Write a Rust function that parses an ISO 8601 date and returns day of week, with comments.","Give me a 5-day vegetarian dinner plan with a shopping list.","Summarize the causes of the First World War in about 250 words.","Write a short story about a lighthouse keeper who finds a letter."]
Q=["How do vaccines train the immune system?","Write a C function for binary search and explain its edge cases.","Plan a weekend in Lisbon for two people who like food.","Explain the difference between TCP and UDP with an analogy.","Write a poem about rain in a big city, then explain its images."]
if "new" in sys.argv: P=Q
n=w=s=0
for temp in (0,) if "quick" in sys.argv else (0,1):
    n=s=a=d=0
    for p in P:
        r=urllib.request.Request(t.U,json.dumps(dict(messages=[{"role":"user","content":p}],max_tokens=300,temperature=temp,seed=5,reasoning_effort="off",chat_template_kwargs={"enable_thinking":False})).encode(),{"Content-Type":"application/json"})
        j=json.load(urllib.request.urlopen(r)); T=j["timings"]; n+=j["usage"]["completion_tokens"]; s+=T["predicted_ms"]/1e3; a+=T.get("draft_n_accepted",0); d+=T.get("draft_n",0)
    print(f"temperature {temp}: {n} tokens, {n/s:.1f} tok/s, {a} of {d} drafts right",flush=True)
