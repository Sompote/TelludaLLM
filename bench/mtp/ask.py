"""Send a fixed greedy completion and report generation and draft acceptance."""
import json
from pathlib import Path
import sys
import urllib.request


def complete(port, tokens, timeout=3600):
    body = {
        "prompt": "<|im_start|>user\nExplain soil consolidation and Terzaghi's one-dimensional theory "
                  "for an engineering student.<|im_end|>\n<|im_start|>assistant\n",
        "n_predict": tokens, "temperature": 0, "top_k": 1, "cache_prompt": False,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        json.dumps(body).encode(), {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def format_timing(t):
    return (f"pp {t['prompt_per_second']:.2f} tok/s  tg {t['predicted_per_second']:.2f} tok/s  n={t['predicted_n']}"
            f"  draft {t.get('draft_n','-')} accepted {t.get('draft_n_accepted','-')}")


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "8099"
    tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    result = complete(port, tokens)
    print(format_timing(result["timings"]))
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(result["content"], encoding="utf-8")
