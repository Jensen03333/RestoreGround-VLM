import time
from pathlib import Path

import requests

from .io import sha


def fetch(url, target, *, digest=None, max_bytes, session=None):
    target = Path(target)
    if target.is_file() and (not digest or sha(target) == digest):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    client = session or requests
    for attempt in range(3):
        try:
            with client.get(url, stream=True, timeout=(8, 25)) as response:
                response.raise_for_status()
                size = 0
                with part.open("wb") as dest:
                    for chunk in response.iter_content(256 * 1024):
                        size += len(chunk)
                        if size > max_bytes:
                            raise ValueError(f"Download exceeds byte cap for {target.name}")
                        dest.write(chunk)
            if not size or (digest and sha(part) != digest):
                raise ValueError(f"Empty file or SHA-256 mismatch for {target.name}")
            part.replace(target)
            return target
        except (requests.RequestException, ValueError) as exc:
            part.unlink(missing_ok=True)
            if attempt == 2:
                # Presigned URLs can contain temporary access parameters. Log only the public input.
                raise RuntimeError(f"Download failed for {url.split('?')[0]} ({type(exc).__name__})") from None
            time.sleep(1 + attempt)
