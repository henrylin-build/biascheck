import { linearSumAssignment } from './hungarian';
import type { CandidateScore, ConfidenceTier, GalleryJson } from './types';

export interface MatchOutcome {
  member: string | null;
  score: number;
  confidence: ConfidenceTier;
  topCandidates: CandidateScore[];
}

export function l2Normalize(vec: Float32Array): Float32Array {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    if (!Number.isFinite(v)) {
      return new Float32Array(vec.length);
    }
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (!Number.isFinite(norm) || norm < 1e-12) {
    return new Float32Array(vec.length);
  }
  const out = new Float32Array(vec.length);
  const inv = 1.0 / norm;
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] * inv;
  }
  return out;
}

export function cosineDot(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) {
    throw new Error(`Vector dimension mismatch: ${a.length} !== ${b.length}`);
  }
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

export class ClosedSetMatcher {
  readonly members: string[];
  readonly centroids: Float32Array[];

  constructor(gallery: GalleryJson) {
    this.members = Object.keys(gallery.members);
    this.centroids = this.members.map((m) => l2Normalize(new Float32Array(gallery.members[m])));
  }

  computeSimilarityMatrix(embeddings: readonly Float32Array[]): number[][] {
    return embeddings.map((rawEmb) => {
      const emb = l2Normalize(rawEmb);
      return this.centroids.map((c) => cosineDot(emb, c));
    });
  }

  matchFaces(
    embeddings: readonly Float32Array[],
    options: {
      threshold?: number;
      highThreshold?: number;
      allowDuplicates?: boolean;
    } = {}
  ): MatchOutcome[] {
    const nFaces = embeddings.length;
    if (nFaces === 0) return [];

    const threshold = options.threshold ?? 0.30;
    const highThreshold = options.highThreshold ?? 0.40;
    const allowDuplicates = options.allowDuplicates ?? false;

    const simMatrix = this.computeSimilarityMatrix(embeddings);
    return this.matchFromSimilarityMatrix(simMatrix, threshold, highThreshold, allowDuplicates);
  }

  matchFromSimilarityMatrix(
    simMatrix: readonly (readonly number[])[],
    threshold = 0.30,
    highThreshold = 0.40,
    allowDuplicates = false
  ): MatchOutcome[] {
    const nFaces = simMatrix.length;
    const nMembers = this.members.length;
    if (nFaces === 0) return [];

    const makeTopCandidates = (row: readonly number[]): CandidateScore[] =>
      row
        .map((score, i) => ({ member: this.members[i], score }))
        .sort((a, b) => {
          const sa = Number.isFinite(a.score) ? a.score : -Infinity;
          const sb = Number.isFinite(b.score) ? b.score : -Infinity;
          return sb - sa;
        })
        .slice(0, 3);

    if (nMembers === 0) {
      return simMatrix.map(() => ({
        member: null,
        score: 0,
        confidence: 'unknown',
        topCandidates: [],
      }));
    }

    if (allowDuplicates) {
      return simMatrix.map((row) => {
        const top = makeTopCandidates(row);
        const best = top[0];
        if (!best || !Number.isFinite(best.score) || best.score < threshold) {
          return {
            member: null,
            score: best && Number.isFinite(best.score) ? best.score : 0,
            confidence: 'unknown',
            topCandidates: top,
          };
        }
        return {
          member: best.member,
          score: best.score,
          confidence: best.score >= highThreshold ? 'high' : 'medium',
          topCandidates: top,
        };
      });
    }

    // Augment (N x M) similarity matrix with N dummy "unknown" columns at utility = threshold - 1e-9.
    // Cost matrix = -augmented so linearSumAssignment maximizes total similarity.
    // Using -threshold + 1e-9 breaks exact score === threshold ties deterministically in favor of
    // the real member column (matching allowDuplicates's >= threshold semantics), while any face
    // strictly below threshold prefers a dummy column and cannot distort other matches.
    const dummyCost = -threshold + 1e-9;
    const costMatrix: number[][] = simMatrix.map((row) => {
      const negRow = new Array<number>(nMembers + nFaces);
      for (let m = 0; m < nMembers; m++) {
        negRow[m] = -row[m];
      }
      for (let d = 0; d < nFaces; d++) {
        negRow[nMembers + d] = dummyCost;
      }
      return negRow;
    });

    const cols = linearSumAssignment(costMatrix);
    return simMatrix.map((row, r) => {
      const top = makeTopCandidates(row);
      const assignedCol = cols[r];
      if (assignedCol >= 0 && assignedCol < nMembers && row[assignedCol] >= threshold) {
        const assignedMember = this.members[assignedCol];
        const score = row[assignedCol];
        const topCandidates = top.some((c) => c.member === assignedMember)
          ? top
          : [
              ...top.slice(0, Math.min(2, top.length)),
              { member: assignedMember, score },
            ];
        return {
          member: assignedMember,
          score,
          confidence: score >= highThreshold ? 'high' : 'medium',
          topCandidates,
        };
      }
      return {
        member: null,
        score: top[0]?.score ?? 0,
        confidence: 'unknown',
        topCandidates: top,
      };
    });
  }
}
