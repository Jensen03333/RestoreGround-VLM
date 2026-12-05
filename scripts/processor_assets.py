"""Fetch only the pinned public processor/config files for an offline local check."""
from pathlib import Path
from restoreground.download import fetch
from restoreground.io import Guard,readj

ASSETS=("chat_template.json","config.json","generation_config.json","merges.txt","preprocessor_config.json",
        "tokenizer.json","tokenizer_config.json","vocab.json")


if __name__=="__main__":
    config=readj("configs/model.json")
    guard=Guard("processor_metadata")
    for name in ASSETS:
        guard.check()
        url=f"https://huggingface.co/{config['id']}/resolve/{config['revision']}/{name}"
        p=fetch(url,Path("data/cache/qwen_processor")/name,max_bytes=9_000_000)
        print(name,p.stat().st_size)
