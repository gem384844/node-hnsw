# HNSW JS (ESM)

Pure Node.js implementation of **HNSW (Hierarchical Navigable Small World)** for approximate nearest neighbor search. The index is implemented from scratch, uses modern ESM syntax, and supports persistence with background syncing.

## Features

- Pure JavaScript / Node.js (no native dependencies)
- ESM module format
- Add vectors and search KNN
- Save/load from disk
- Background syncing every second when the index is dirty
- Mutex-based synchronization to avoid race conditions

## Installation

```bash
npm install hnsw-js
```

## Usage

```js
import { HNSWIndex } from "hnsw-js";

const index = new HNSWIndex(3, {
  M: 16,
  efConstruction: 200,
  efSearch: 50,
  metric: "cosine",
  filePath: "./index.json",
  autoSyncIntervalMs: 1000
});

await index.addPoint([0.1, 0.2, 0.3]);
await index.addPoint([0.1, 0.3, 0.4], "custom-id");

const results = await index.searchKnn([0.12, 0.22, 0.33], 2);
console.log(results);

// Persist immediately
await index.saveToFile();

// Gracefully stop syncing and write final snapshot
await index.close();
```

## API

### `new HNSWIndex(dimensions, options)`

- `dimensions` (number): vector dimensionality.
- `options` (object):
  - `M` (number, default 16): max neighbors per layer (layer 0 uses `2*M`).
  - `efConstruction` (number, default 200): candidate list size for inserts.
  - `efSearch` (number, default 50): default candidate list size for queries.
  - `metric` ("l2" | "cosine", default "l2"): distance function.
  - `filePath` (string | null): if set, auto-sync starts immediately.
  - `autoSyncIntervalMs` (number, default 1000): background sync interval.

### `await index.addPoint(vector, id?)`

Insert a new vector. If `id` is omitted, an incrementing numeric id is assigned.

### `await index.searchKnn(query, k, efSearch?)`

Search the `k` nearest neighbors. Returns an array of `{ id, distance }`.

### `await index.saveToFile(filePath?)`

Serialize the index to disk. Uses `filePath` if provided, otherwise uses the path configured in the constructor.

### `HNSWIndex.loadFromFile(filePath)`

Static helper to load a saved index file.

### `index.startAutoSync(filePath)`

Start or restart background syncing to a file.

### `index.stopAutoSync()`

Stop the background sync interval.

### `await index.close()`

Flush any pending writes and stop background syncing.

### `index.size()`

Return the number of stored vectors.

## Persistence & Background Syncing

The index tracks a `dirty` flag after inserts. A background interval runs every second (configurable) and flushes the index if dirty. This avoids excessive disk IO while keeping persistence up to date. All mutations and sync operations are guarded by a mutex to prevent race conditions.

## Notes

- This implementation prioritizes clarity and correctness over raw speed.
- For large datasets, consider batching inserts or increasing `efConstruction` for better recall.

## License

MIT
