"""Load the same CSV on every run and fail loudly on an upstream change."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

URL = "https://raw.githubusercontent.com/udacity/deep-learning-v2-pytorch/83d69f31047c0daa0d24c500eb3ba850c3380f89/project-bikesharing/Bike-Sharing-Dataset/day.csv"
SHA = "a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be"


def load():
    path = Path(__file__).parent / ".cache" / "input.csv"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    if sha256(data).hexdigest() != SHA:
        raise ValueError("CSV differs from the pinned source")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    return pd.read_csv(path)
