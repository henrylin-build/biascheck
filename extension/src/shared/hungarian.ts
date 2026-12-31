/**
 * Exact O(n^3) Hungarian algorithm (Kuhn-Munkres / Jonker-Volgenant shortest augmenting path)
 * for rectangular cost matrices (rows <= cols).
 *
 * Returns `assignment[row] = col` minimizing total cost sum(cost[r][assignment[r]]).
 */
export function linearSumAssignment(costMatrix: readonly (readonly number[])[]): number[] {
  const nRows = costMatrix.length;
  if (nRows === 0) return [];
  const nCols = costMatrix[0].length;
  if (nCols < nRows) {
    throw new Error(`linearSumAssignment requires nCols (${nCols}) >= nRows (${nRows})`);
  }

  for (let r = 0; r < nRows; r++) {
    const row = costMatrix[r];
    if (row.length !== nCols) {
      throw new Error(`Jagged cost matrix at row ${r}: expected ${nCols} cols, got ${row.length}`);
    }
    for (let c = 0; c < nCols; c++) {
      if (!Number.isFinite(row[c])) {
        throw new Error(`Non-finite cost matrix entry at (${r}, ${c}): ${row[c]}`);
      }
    }
  }

  // 1-indexed arrays for classic potentials algorithm
  const u = new Float64Array(nRows + 1);
  const v = new Float64Array(nCols + 1);
  const p = new Int32Array(nCols + 1);
  const way = new Int32Array(nCols + 1);

  for (let i = 1; i <= nRows; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(nCols + 1).fill(Infinity);
    const used = new Uint8Array(nCols + 1);

    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;
      const rowCost = costMatrix[i0 - 1];

      for (let j = 1; j <= nCols; j++) {
        if (used[j]) continue;
        const cur = rowCost[j - 1] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }

      if (j1 === 0) {
        throw new Error('Non-finite cost matrix');
      }

      for (let j = 0; j <= nCols; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);

    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }

  const assignment = new Array<number>(nRows).fill(-1);
  for (let j = 1; j <= nCols; j++) {
    if (p[j] > 0) {
      assignment[p[j] - 1] = j - 1;
    }
  }
  return assignment;
}
