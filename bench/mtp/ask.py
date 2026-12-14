# Send one fixed greedy completion to llama-server and print speed + draft acceptance.
import json, sys, urllib.request
port = sys.argv[1] if len(sys.argv) > 1 else "8099"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
body = {"prompt": "<|im_start|>user\nExplain soil consolidation and Terzaghi's one-dimensional theory for an engineering student.<|im_end|>\n<|im_start|>assistant\n",
        "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": False}
r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
t = r["timings"]
print(f"pp {t['prompt_per_second']:.2f} tok/s  tg {t['predicted_per_second']:.2f} tok/s  n={t['predicted_n']}"
      f"  draft {t.get('draft_n','-')} accepted {t.get('draft_n_accepted','-')}")
open(sys.argv[3] if len(sys.argv) > 3 else "/dev/null", "w").write(r["content"])
