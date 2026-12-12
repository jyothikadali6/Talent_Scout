"""Profile each graph node's wall-clock time."""
import os, sys, time, uuid
os.environ.setdefault("ADZUNA_APP_ID",  "ba120620")
os.environ.setdefault("ADZUNA_APP_KEY", "b9ce5a831decbad3072a0d0bbf35b014")

from talent_scout import nodes as _nodes_pkg
import talent_scout.nodes.clarify as _c
import talent_scout.nodes.plan    as _p
import talent_scout.nodes.fetch   as _f
import talent_scout.nodes.analyse as _a
import talent_scout.nodes.brief   as _b
from talent_scout.graph import build_graph

timings = {}

def make_wrapper(name, fn):
    def timed(state):
        t = time.time()
        r = fn(state)
        elapsed = time.time() - t
        timings[name] = elapsed
        print(f"  [{name}] {elapsed:.1f}s", flush=True)
        return r
    return timed

# Patch the node functions directly in the nodes package
import talent_scout.nodes as _n
_n.intake_node   = make_wrapper("intake",   _c.intake_node)
_n.plan_node     = make_wrapper("plan",     _p.plan_node)
_n.fetch_node    = make_wrapper("fetch",    _f.fetch_node)
_n.analyse_node  = make_wrapper("analyse",  _a.analyse_node)
_n.brief_node    = make_wrapper("brief",    _b.brief_node)

g  = build_graph()
t0 = time.time()
state = g.invoke(
    {"request": {"role": "Data Analyst", "location": "Bangalore"}},
    {"configurable": {"thread_id": str(uuid.uuid4())}}
)
total = time.time() - t0
print(f"\nTOTAL: {total:.1f}s  postings={len(state.get('postings') or [])}")
print("Breakdown:", timings)
