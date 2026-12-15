"""LMCache 0.5.8 / 0.6.0rc1 read KVCacheGroup.distinct_specs, which vLLM added in #61452 and removed again in #71176 (2026-12-13,
in this base). The removed property was dict.fromkeys(kv_cache_specs.values()); fall back to that. usage: python3 this.py <lmcache dir>"""
import sys
p = sys.argv[1] + "/integration/vllm/kv_cache_groups.py"
s = open(p).read()
old = "        return list(group.distinct_specs)\n"
new = ("        # vLLM #71176 removed KVCacheGroup.distinct_specs; it was dict.fromkeys(kv_cache_specs.values()).\n"
       "        distinct = getattr(group, \"distinct_specs\", None)\n"
       "        return list(distinct if distinct is not None else dict.fromkeys(specs.values()))\n")
if new in s:
    print("lmcache distinct_specs fallback already applied"); sys.exit()
assert s.count(old) == 1, "lmcache: group_specs not found"
open(p, "w").write(s.replace(old, new))
print("lmcache distinct_specs fallback applied")
