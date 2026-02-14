import { readFile, writeFile } from "node:fs/promises";

class AsyncMutex {
  constructor() {
    this._tail = Promise.resolve();
  }

  async withLock(fn) {
    let release;
    const ready = new Promise((resolve) => {
      release = resolve;
    });
    const prev = this._tail;
    this._tail = this._tail.then(() => ready);
    await prev;
    try {
      return await fn();
    } finally {
      release();
    }
  }
}

const DEFAULT_OPTIONS = {
  M: 16,
  efConstruction: 200,
  efSearch: 50,
  metric: "l2",
  autoSyncIntervalMs: 1000
};

export class HNSWIndex {
  constructor(dimensions, options = {}) {
    if (!Number.isInteger(dimensions) || dimensions <= 0) {
      throw new Error("dimensions must be a positive integer");
    }

    this.dimensions = dimensions;
    this.options = { ...DEFAULT_OPTIONS, ...options };
    this._levelMult = 1 / Math.log(this.options.M);
    this._nodes = new Map();
    this._entryPoint = null;
    this._maxLevel = -1;
    this._idCounter = 0;
    this._mutex = new AsyncMutex();
    this._dirty = false;
    this._filePath = this.options.filePath || null;
    this._autoSyncHandle = null;

    if (this._filePath) {
      this.startAutoSync(this._filePath);
    }
  }

  static async loadFromFile(filePath) {
    const raw = await readFile(filePath, "utf8");
    const data = JSON.parse(raw);

    const index = new HNSWIndex(data.dimensions, data.options);
    index._entryPoint = data.entryPoint;
    index._maxLevel = data.maxLevel;
    index._idCounter = data.idCounter || 0;

    for (const node of data.nodes) {
      const record = {
        id: node.id,
        vector: node.vector,
        level: node.level,
        neighbors: node.neighbors.map((layer) => [...layer]),
        norm: node.norm ?? index._vectorNorm(node.vector)
      };
      index._nodes.set(node.id, record);
    }

    return index;
  }

  startAutoSync(filePath) {
    this._filePath = filePath;
    if (this._autoSyncHandle) {
      clearInterval(this._autoSyncHandle);
    }
    this._autoSyncHandle = setInterval(() => {
      void this._syncIfNeeded().catch(() => undefined);
    }, this.options.autoSyncIntervalMs);
  }

  stopAutoSync() {
    if (this._autoSyncHandle) {
      clearInterval(this._autoSyncHandle);
      this._autoSyncHandle = null;
    }
  }

  async close() {
    await this._syncIfNeeded(true);
    this.stopAutoSync();
  }

  async addPoint(vector, id = null) {
    return this._mutex.withLock(() => {
      this._validateVector(vector);
      const nodeId = id ?? this._nextId();
      if (this._nodes.has(nodeId)) {
        throw new Error(`id ${nodeId} already exists`);
      }

      const level = this._randomLevel();
      const node = {
        id: nodeId,
        vector,
        level,
        neighbors: Array.from({ length: level + 1 }, () => []),
        norm: this.options.metric === "cosine" ? this._vectorNorm(vector) : null
      };

      if (this._entryPoint === null) {
        this._nodes.set(nodeId, node);
        this._entryPoint = nodeId;
        this._maxLevel = level;
        this._dirty = true;
        return nodeId;
      }

      this._nodes.set(nodeId, node);

      let currentEntry = this._entryPoint;
      let currentDist = this._distance(vector, this._nodes.get(currentEntry));

      for (let layer = this._maxLevel; layer > level; layer -= 1) {
        const result = this._searchLayerGreedy(vector, currentEntry, currentDist, layer);
        currentEntry = result.id;
        currentDist = result.distance;
      }

      const maxLayer = Math.min(level, this._maxLevel);
      for (let layer = maxLayer; layer >= 0; layer -= 1) {
        const candidates = this._searchLayer(vector, [currentEntry], this.options.efConstruction, layer);
        const neighbors = this._selectNeighbors(candidates, this._maxNeighbors(layer));
        node.neighbors[layer] = neighbors.map((item) => item.id);
        for (const neighbor of neighbors) {
          this._connectNodes(nodeId, neighbor.id, layer);
        }
      }

      this._nodes.set(nodeId, node);
      if (level > this._maxLevel) {
        this._entryPoint = nodeId;
        this._maxLevel = level;
      }

      this._dirty = true;
      return nodeId;
    });
  }

  async searchKnn(vector, k, efSearch = null) {
    return this._mutex.withLock(() => {
      this._validateVector(vector);
      if (this._entryPoint === null) {
        return [];
      }

      const ef = efSearch ?? this.options.efSearch;
      let currentEntry = this._entryPoint;
      let currentDist = this._distance(vector, this._nodes.get(currentEntry));

      for (let layer = this._maxLevel; layer > 0; layer -= 1) {
        const result = this._searchLayerGreedy(vector, currentEntry, currentDist, layer);
        currentEntry = result.id;
        currentDist = result.distance;
      }

      const candidates = this._searchLayer(vector, [currentEntry], Math.max(ef, k), 0);
      candidates.sort((a, b) => a.distance - b.distance);
      return candidates.slice(0, k).map((item) => ({ id: item.id, distance: item.distance }));
    });
  }

  async saveToFile(filePath = null) {
    const targetPath = filePath ?? this._filePath;
    if (!targetPath) {
      throw new Error("filePath is required to save the index");
    }

    await this._mutex.withLock(async () => {
      await this._writeSnapshot(targetPath);
      this._dirty = false;
    });
  }

  size() {
    return this._nodes.size;
  }

  async _syncIfNeeded(force = false) {
    if (!this._filePath) {
      return;
    }

    await this._mutex.withLock(async () => {
      if (!this._dirty && !force) {
        return;
      }
      await this._writeSnapshot(this._filePath);
      this._dirty = false;
    });
  }

  async _writeSnapshot(filePath) {
    const payload = {
      dimensions: this.dimensions,
      options: { ...this.options, filePath: null },
      entryPoint: this._entryPoint,
      maxLevel: this._maxLevel,
      idCounter: this._idCounter,
      nodes: [...this._nodes.values()].map((node) => ({
        id: node.id,
        vector: node.vector,
        level: node.level,
        neighbors: node.neighbors,
        norm: node.norm
      }))
    };

    await writeFile(filePath, JSON.stringify(payload));
  }

  _connectNodes(sourceId, targetId, layer) {
    const source = this._nodes.get(sourceId);
    const target = this._nodes.get(targetId);
    if (!source || !target) {
      return;
    }

    if (!source.neighbors[layer]) {
      source.neighbors[layer] = [];
    }

    if (!source.neighbors[layer].includes(targetId)) {
      source.neighbors[layer].push(targetId);
    }

    if (!target.neighbors[layer]) {
      target.neighbors[layer] = [];
    }

    if (!target.neighbors[layer].includes(sourceId)) {
      target.neighbors[layer].push(sourceId);
      const maxNeighbors = this._maxNeighbors(layer);
      if (target.neighbors[layer].length > maxNeighbors) {
        const candidates = target.neighbors[layer]
          .map((id) => ({
            id,
            distance: this._distance(target.vector, this._nodes.get(id))
          }))
          .sort((a, b) => a.distance - b.distance)
          .slice(0, maxNeighbors)
          .map((item) => item.id);
        target.neighbors[layer] = candidates;
      }
    }
  }

  _searchLayerGreedy(vector, entryId, entryDistance, layer) {
    let currentId = entryId;
    let currentDistance = entryDistance;
    let improved = true;

    while (improved) {
      improved = false;
      const neighbors = this._nodes.get(currentId)?.neighbors[layer] ?? [];
      for (const neighborId of neighbors) {
        const neighbor = this._nodes.get(neighborId);
        if (!neighbor) {
          continue;
        }
        const dist = this._distance(vector, neighbor);
        if (dist < currentDistance) {
          currentDistance = dist;
          currentId = neighborId;
          improved = true;
        }
      }
    }

    return { id: currentId, distance: currentDistance };
  }

  _searchLayer(vector, entryPoints, ef, layer) {
    const visited = new Set(entryPoints);
    const candidates = entryPoints.map((id) => ({
      id,
      distance: this._distance(vector, this._nodes.get(id))
    }));
    const results = [...candidates];

    while (candidates.length > 0) {
      candidates.sort((a, b) => a.distance - b.distance);
      const current = candidates.shift();
      results.sort((a, b) => a.distance - b.distance);
      const worst = results[results.length - 1];

      if (results.length >= ef && current.distance > worst.distance) {
        break;
      }

      const neighbors = this._nodes.get(current.id)?.neighbors[layer] ?? [];
      for (const neighborId of neighbors) {
        if (visited.has(neighborId)) {
          continue;
        }
        visited.add(neighborId);
        const neighbor = this._nodes.get(neighborId);
        if (!neighbor) {
          continue;
        }
        const dist = this._distance(vector, neighbor);
        if (results.length < ef || dist < worst.distance) {
          candidates.push({ id: neighborId, distance: dist });
          results.push({ id: neighborId, distance: dist });
          if (results.length > ef) {
            results.sort((a, b) => a.distance - b.distance);
            results.pop();
          }
        }
      }
    }

    return results;
  }

  _selectNeighbors(candidates, maxNeighbors) {
    return [...candidates]
      .sort((a, b) => a.distance - b.distance)
      .slice(0, maxNeighbors);
  }

  _maxNeighbors(layer) {
    if (layer === 0) {
      return this.options.M * 2;
    }
    return this.options.M;
  }

  _randomLevel() {
    const u = 1 - Math.random();
    return Math.floor(-Math.log(u) * this._levelMult);
  }

  _nextId() {
    const id = this._idCounter;
    this._idCounter += 1;
    return id;
  }

  _validateVector(vector) {
    if (!Array.isArray(vector) || vector.length !== this.dimensions) {
      throw new Error(`vector must be an array of length ${this.dimensions}`);
    }
  }

  _distance(vector, node) {
    if (!node) {
      return Number.POSITIVE_INFINITY;
    }
    if (this.options.metric === "cosine") {
      const dot = this._dot(vector, node.vector);
      const norm = this._vectorNorm(vector);
      const denom = norm * (node.norm || 1);
      if (denom === 0) {
        return 1;
      }
      return 1 - dot / denom;
    }

    let sum = 0;
    for (let i = 0; i < vector.length; i += 1) {
      const diff = vector[i] - node.vector[i];
      sum += diff * diff;
    }
    return sum;
  }

  _dot(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i += 1) {
      sum += a[i] * b[i];
    }
    return sum;
  }

  _vectorNorm(vector) {
    return Math.sqrt(this._dot(vector, vector));
  }
}
