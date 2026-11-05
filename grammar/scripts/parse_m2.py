from pathlib import Path
def parse_m2(path: Path):
    sentences = []

    current_source = None
    current_annotations = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.rstrip("\n")

            if not line:
                continue

            if line.startswith("S "):
                if current_source is not None:
                    sentences.append({
                        "source": current_source,
                        "annotations": current_annotations,
                    })

                current_source = line[2:]
                current_annotations = []

            elif line.startswith("A "):
                parts = line.split("|||")
                span = parts[0].split()

                current_annotations.append({
                    "start": int(span[1]),
                    "end": int(span[2]),
                    "error_type": parts[1],
                    "correction": parts[2],
                })

    if current_source is not None:
        sentences.append({
            "source": current_source,
            "annotations": current_annotations,
        })

    return sentences