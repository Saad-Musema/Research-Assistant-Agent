import type { LibraryDoc } from "../lib/types";

const fixture = {
  "docs": [
    {
      "doc_id": "example-a",
      "title": "Example Paper A: Predictive Coding Networks Under Sequential Task Training",
      "origin": "file",
      "path": "papers/example-a.pdf",
      "authors": [
        "Author One",
        "Author Two"
      ],
      "year": 2024,
      "n_chunks": 58
    },
    {
      "doc_id": "example-b",
      "title": "Example Paper B: Local Error Signals and Synaptic Stability",
      "origin": "file",
      "path": "papers/example-b.pdf",
      "authors": [
        "Author Three"
      ],
      "year": 2023,
      "n_chunks": 44
    },
    {
      "doc_id": "example-c",
      "title": "Example Paper C: Replay-Augmented Predictive Coding",
      "origin": "arxiv",
      "path": null,
      "authors": [
        "Author Four",
        "Author Five"
      ],
      "year": 2025,
      "n_chunks": 31
    },
    {
      "doc_id": "example-d",
      "title": "Example Paper D: Benchmarking Forgetting in Energy-Based Networks",
      "origin": "file",
      "path": "papers/example-d.pdf",
      "authors": [
        "Author Six"
      ],
      "year": 2025,
      "n_chunks": 62
    },
    {
      "doc_id": "example-e",
      "title": "Example Paper E: A Survey of Continual Learning Metrics",
      "origin": "arxiv",
      "path": null,
      "authors": [
        "Author Seven"
      ],
      "year": null,
      "n_chunks": 17
    }
  ]
} satisfies { docs: LibraryDoc[] };

export default fixture;
