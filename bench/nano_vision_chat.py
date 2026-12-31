"""Check Nano image retries and same-size replacement on a running local Scoria API."""
import argparse
import base64
import io
import json
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw


def request(port, color, background):
    image = Image.new("RGB", (224, 224), background)
    draw = ImageDraw.Draw(image)
    draw.ellipse((35, 35, 189, 189), fill=color)
    png = io.BytesIO()
    image.save(png, "PNG")
    url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    content = [{"type": "image_url", "image_url": {"url": url}},
               {"type": "text", "text": "What color is the circle? Reply with just the color."}]
    body = {"model": "nemochonk-nano-95b-a7b", "messages": [{"role": "user", "content": content}],
            "temperature": 0, "max_tokens": 128, "reasoning_effort": "low"}
    req = Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as res:
        data = json.load(res)
    text = data["choices"][0]["message"]["content"]
    usage = data["usage"]
    reused = usage["prompt_tokens_details"]["cached_tokens"]
    print(color, text, usage["prompt_tokens"], reused, flush=True)
    assert color in text.lower()
    return reused, usage["prompt_tokens"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18099)
    args = parser.parse_args()
    request(args.port, "red", "blue")
    reused, n = request(args.port, "red", "blue")
    assert reused == n
    assert request(args.port, "green", "yellow")[0] == 0
