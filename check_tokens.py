import sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from transformers import AutoTokenizer
import statistics as st

tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-3B')

lengths = []
samples_info = []

with open('sft.jsonl', encoding='utf-8') as f:
    for idx, line in enumerate(f):
        item = json.loads(line)
        tokens = tok.encode(item['prompt'])
        comp_tokens = tok.encode(item['completion'])
        total = len(tokens)
        lengths.append(total)
        if idx < 5:
            samples_info.append({
                'id': item['id'],
                'prompt_tokens': len(tokens),
                'completion_tokens': len(comp_tokens),
                'prompt_preview': item['prompt'][:140].replace('\n', ' ')
            })

print('=== 5 BƯỚC MẪU ĐẦU TIÊN VÀ ĐỘ DÀI TOKEN ===')
for s in samples_info:
    print(f"ID: {s['id']} | Prompt: {s['prompt_tokens']} tokens | Completion: {s['completion_tokens']} tokens")
    print(f"  Snippet: {s['prompt_preview']}...\n")

print('=== THỐNG KÊ ĐỘ DÀI TOKEN (TOÀN BỘ SFT.JSONL) ===')
print('Tổng số mẫu SFT bước (steps):', len(lengths))
print('Min tokens:', min(lengths))
print('Mean tokens:', round(st.mean(lengths), 1))
print('Median tokens:', round(st.median(lengths), 1))
print('Max tokens:', max(lengths))
lengths_sorted = sorted(lengths)
p90 = lengths_sorted[int(len(lengths)*0.90)]
p95 = lengths_sorted[int(len(lengths)*0.95)]
p99 = lengths_sorted[int(len(lengths)*0.99)]
print(f'Percentile 90: {p90} tokens')
print(f'Percentile 95: {p95} tokens')
print(f'Percentile 99: {p99} tokens')

