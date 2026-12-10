"""Descarga el grafo REAL de citas entre los 36 artículos del corpus (transferencia de la PC5).

Fuente: Semantic Scholar Academic Graph API (pública y gratuita, sin clave):
  GET https://api.semanticscholar.org/graph/v1/paper/arXiv:{id}/references?fields=externalIds,title
Solo se envían identificadores arXiv públicos. La respuesta cruda se guarda en
`pc5/data/citation_graph_raw.json` (con la fecha de descarga). Las aristas dentro del corpus van a
`pc5/data/citation_graph.json`. El experimento lee SOLO esa instantánea: no depende de la red.

Uso:  python pc5/src/fetch_citation_graph.py      (≈ 2-4 min por las pausas del límite de solicitudes)
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PC5 = Path(__file__).resolve().parent.parent
ROOT = PC5.parent
URL = "https://api.semanticscholar.org/graph/v1/paper/arXiv:{}/references?fields=externalIds,title&limit=1000"


def get(url: str, tries: int = 8) -> dict:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cc0f4-course-project"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(3 * (i + 1))
                continue
            raise
    raise RuntimeError(f"sin respuesta: {url}")


def main():
    corpus = [json.loads(l) for l in (ROOT / "data" / "corpus.jsonl").read_text().splitlines()]
    ids = [d["doc_id"] for d in corpus]
    raw = {"source": "Semantic Scholar Academic Graph API, /paper/arXiv:{id}/references",
           "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "papers": {}}
    for i, pid in enumerate(ids):
        data = get(URL.format(pid))
        refs = [{"title": (r.get("citedPaper") or {}).get("title"),
                 "arxiv": ((r.get("citedPaper") or {}).get("externalIds") or {}).get("ArXiv")}
                for r in data.get("data", [])]
        raw["papers"][pid] = {"n_references": len(refs), "references": refs}
        print(f"{i + 1:2d}/{len(ids)} {pid}: {len(refs)} referencias", flush=True)
        time.sleep(1.5)
    (PC5 / "data" / "citation_graph_raw.json").write_text(json.dumps(raw, indent=1, ensure_ascii=False))
    edges = sorted({(c, r["arxiv"]) for c, v in raw["papers"].items() for r in v["references"]
                    if r["arxiv"] in ids and r["arxiv"] != c})
    graph = {"source": raw["source"], "retrieved_at": raw["retrieved_at"],
             "raw_sha256": hashlib.sha256((PC5 / "data" / "citation_graph_raw.json").read_bytes()).hexdigest(),
             "nodes": ids, "edges_citing_to_cited": [list(e) for e in edges],
             "papers_without_reference_data": [p for p, v in raw["papers"].items() if v["n_references"] == 0]}
    (PC5 / "data" / "citation_graph.json").write_text(json.dumps(graph, indent=1))
    print(f"aristas dentro del corpus: {len(edges)}; sin datos de referencias: {graph['papers_without_reference_data']}")


if __name__ == "__main__":
    main()
