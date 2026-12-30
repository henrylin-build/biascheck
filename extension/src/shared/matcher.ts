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
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq);
  if (norm < 1e-12) return vec;
  const out = new Float32Array(vec.length);
  const inv = 1.0 / norm;
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] * inv;
  }
  return out;
}

export function cosineDot(a: Float32Array, b: Float32Array): number {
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
        .sort((a, b) => b.score - a.score)
        .slice(0, 3);

    if (allowDuplicates) {
      return simMatrix.map((row) => {
        const top = makeTopCandidates(row);
        const best = top[0];
        if (!best || best.score < threshold) {
          return {
            member: null,
            score: best?.score ?? 0,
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

    // Augment (N x M) similarity matrix with N dummy "unknown" columns at utility = threshold.
    // Cost matrix = -augmented so linearSumAssignment maximizes total similarity.
    // Any face below threshold strictly prefers a dummy column and cannot distort other matches.
    const costMatrix: number[][] = simMatrix.map((row) => {
      const negRow = new Array<number>(nMembers + nFaces);
      for (let m = 0; m < nMembers; m++) {
        negRow[m] = -row[m];
      }
      for (let d = 0; d < nFaces; d++) {
        negRow[nMembers + d] = -threshold;
      }
      return negRow;
    });

    const cols = linearSumAssignment(costMatrix);
    return simMatrix.map((row, r) => {
      const top = makeTopCandidates(row);
      const assignedCol = cols[r];
      if (assignedCol >= 0 && assignedCol < nMembers && row[assignedCol] >= threshold) {
        const score = row[assignedCol];
        return {
          member: this.members[assignedCol],
          score,
          confidence: score >= highThreshold ? 'high' : 'medium',
          topCandidates: top,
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
