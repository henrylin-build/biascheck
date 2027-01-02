import { linearSumAssignment } from './hungarian';
import type {
  CandidateScore,
  ConfidenceTier,
  GalleryJson,
  GroupConfig,
  MemberMeta,
} from './types';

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

export interface MultiGroupEntry {
  groupId: string;
  member: string;
  centroid: Float32Array;
  /** Optional canonical person ID shared across sibling sub-units (e.g. NCT DREAM / NCT 127). */
  canonicalId?: string;
}

export interface MultiGroupMatchOutcome {
  groupId: string | null;
  member: string | null;
  score: number;
  confidence: ConfidenceTier;
  topCandidates: CandidateScore[];
}

export interface MultiGroupMatchOptions {
  threshold?: number;
  highThreshold?: number;
  allowDuplicates?: boolean;
  /** Minimum gap between assigned idol and closest distinct idol (cross-group safeguard). */
  minMargin?: number;
  /** Prune Hungarian columns to the union of each face's top-K entries when pool is large. */
  topKPrune?: number;
}

const SAME_PERSON_CENTROID_COSINE = 0.75;
const SUB_UNIT_PREFIXES = ['nct_'] as const;

function getCanonicalFamily(groupId: string): string {
  for (const prefix of SUB_UNIT_PREFIXES) {
    if (groupId.startsWith(prefix)) {
      return prefix.slice(0, -1);
    }
  }
  return groupId;
}

/**
 * Derive a canonical member identity key that matches the same person across
 * sibling sub-units (e.g. `nct_dream::HAECHAN` and `nct_127::HAECHAN`) without
 * colliding unrelated idols who share a stageName/koreanName/birthYear across
 * distinct groups (e.g. `nmixx::JIWOO` vs `triples::JIWOO`).
 */
export function buildMemberCanonicalId(
  groupId: string,
  member: Pick<MemberMeta, 'stageName' | 'koreanName' | 'birthYear'>
): string {
  const family = getCanonicalFamily(groupId);
  return `${family}::${member.stageName.trim().toLowerCase()}::${member.koreanName.trim()}::${member.birthYear}`;
}

export function isSamePersonEntry(a: MultiGroupEntry, b: MultiGroupEntry): boolean {
  if (a.canonicalId && b.canonicalId && a.canonicalId === b.canonicalId) {
    return true;
  }
  return cosineDot(a.centroid, b.centroid) >= SAME_PERSON_CENTROID_COSINE;
}

export function galleryToMultiGroupEntries(
  gallery: GalleryJson,
  groupMeta?: GroupConfig
): MultiGroupEntry[] {
  const memberMetaByStage = new Map<string, MemberMeta>();
  if (groupMeta) {
    for (const m of groupMeta.members) {
      memberMetaByStage.set(m.stageName, m);
    }
  }

  return Object.entries(gallery.members).map(([member, vec]) => {
    const meta = memberMetaByStage.get(member);
    return {
      groupId: gallery.groupId,
      member,
      centroid: l2Normalize(new Float32Array(vec)),
      ...(meta ? { canonicalId: buildMemberCanonicalId(gallery.groupId, meta) } : {}),
    };
  });
}

/**
 * Multi-group closed/open-set matcher keyed by `(groupId, member)` so duplicate
 * stage names across groups (e.g. IVE YUJIN vs Kep1er YUJIN) never collide.
 * Supports Top-K Hungarian pruning and Top1-Top2 margin guards for 350-idol search.
 */
export class MultiGroupMatcher {
  readonly entries: MultiGroupEntry[];

  constructor(entries: readonly MultiGroupEntry[]) {
    this.entries = entries.map((e) => ({
      groupId: e.groupId,
      member: e.member,
      centroid: l2Normalize(e.centroid),
      ...(e.canonicalId ? { canonicalId: e.canonicalId } : {}),
    }));
  }

  private findSecondDistinctScore(
    row: readonly number[],
    assignedIdx: number,
    claimedScores?: ReadonlyMap<number, number>
  ): number {
    const assignedEntry = this.entries[assignedIdx];
    let secondBest = -Infinity;
    for (let i = 0; i < row.length; i++) {
      if (i === assignedIdx) continue;
      const s = row[i];
      if (!Number.isFinite(s) || s <= secondBest) continue;
      // Ignore entries already claimed by another confirmed face at a strictly higher score
      if (claimedScores) {
        const claimedScore = claimedScores.get(i);
        if (claimedScore !== undefined && claimedScore > s) {
          continue;
        }
      }
      // Ignore same-person sub-unit entries (e.g. NCT DREAM MARK/HAECHAN vs NCT 127 MARK/HAECHAN)
      if (isSamePersonEntry(assignedEntry, this.entries[i])) {
        continue;
      }
      secondBest = s;
    }
    return Number.isFinite(secondBest) ? secondBest : 0;
  }

  private finalizeOutcome(
    row: readonly number[],
    assignedIdx: number,
    threshold: number,
    highThreshold: number,
    minMargin: number,
    claimedScores?: ReadonlyMap<number, number>
  ): MultiGroupMatchOutcome {
    const topIndexed = row
      .map((score, idx) => ({ idx, score: Number.isFinite(score) ? score : -Infinity }))
      .sort((a, b) => b.score - a.score)
      .slice(0, 3);

    const topCandidates: CandidateScore[] = topIndexed
      .filter((x) => Number.isFinite(x.score))
      .map((x) => ({
        member: this.entries[x.idx].member,
        groupId: this.entries[x.idx].groupId,
        score: x.score,
      }));

    if (assignedIdx < 0 || assignedIdx >= this.entries.length) {
      return {
        groupId: null,
        member: null,
        score: topCandidates[0]?.score ?? 0,
        confidence: 'unknown',
        topCandidates,
      };
    }

    const score = row[assignedIdx];
    if (!Number.isFinite(score) || score < threshold) {
      return {
        groupId: null,
        member: null,
        score: topCandidates[0]?.score ?? 0,
        confidence: 'unknown',
        topCandidates,
      };
    }

    let confidence: ConfidenceTier = score >= highThreshold ? 'high' : 'medium';
    if (minMargin > 0) {
      const secondScore = this.findSecondDistinctScore(row, assignedIdx, claimedScores);
      const margin = score - secondScore;
      if (margin < minMargin) {
        if (score < highThreshold) {
          return {
            groupId: null,
            member: null,
            score,
            confidence: 'unknown',
            topCandidates,
          };
        }
        confidence = 'medium';
      }
    }

    const entry = this.entries[assignedIdx];
    const finalTop = topCandidates.some(
      (c) => c.member === entry.member && c.groupId === entry.groupId
    )
      ? topCandidates
      : [
          ...topCandidates.slice(0, Math.min(2, topCandidates.length)),
          { member: entry.member, groupId: entry.groupId, score },
        ];

    return {
      groupId: entry.groupId,
      member: entry.member,
      score,
      confidence,
      topCandidates: finalTop,
    };
  }

  matchFaces(
    embeddings: readonly Float32Array[],
    options: MultiGroupMatchOptions = {}
  ): MultiGroupMatchOutcome[] {
    const nFaces = embeddings.length;
    if (nFaces === 0) return [];

    const threshold = options.threshold ?? 0.30;
    const highThreshold = options.highThreshold ?? 0.40;
    const allowDuplicates = options.allowDuplicates ?? false;
    const minMargin = options.minMargin ?? 0;
    const topKPrune = options.topKPrune ?? 0;

    const nEntries = this.entries.length;
    if (nEntries === 0) {
      return embeddings.map(() => ({
        groupId: null,
        member: null,
        score: 0,
        confidence: 'unknown',
        topCandidates: [],
      }));
    }

    const normEmbeddings = embeddings.map((e) => l2Normalize(e));
    const simMatrix: number[][] = normEmbeddings.map((emb) =>
      this.entries.map((entry) => cosineDot(emb, entry.centroid))
    );

    if (allowDuplicates) {
      return simMatrix.map((row) => {
        let bestIdx = -1;
        let bestScore = -Infinity;
        for (let i = 0; i < row.length; i++) {
          if (Number.isFinite(row[i]) && row[i] > bestScore) {
            bestScore = row[i];
            bestIdx = i;
          }
        }
        return this.finalizeOutcome(row, bestIdx, threshold, highThreshold, minMargin);
      });
    }

    // Optional Top-K pruning keeps Hungarian O(N^2 * M) sub-millisecond even on 350+ idols.
    // Always keep at least `nFaces` top candidates per face so 13-24 face groups remain optimal.
    let colIndices: number[];
    const k = Math.max(topKPrune, nFaces);
    if (topKPrune > 0 && nEntries > k * 2) {
      const keepSet = new Set<number>();
      for (const row of simMatrix) {
        const ranked = row
          .map((score, idx) => ({ idx, score: Number.isFinite(score) ? score : -Infinity }))
          .sort((a, b) => b.score - a.score)
          .slice(0, k);
        for (const item of ranked) {
          if (Number.isFinite(item.score)) keepSet.add(item.idx);
        }
      }
      colIndices = Array.from(keepSet).sort((a, b) => a - b);
    } else {
      colIndices = Array.from({ length: nEntries }, (_, i) => i);
    }

    const nCols = colIndices.length;
    const dummyCost = -threshold + 1e-9;
    const costMatrix: number[][] = simMatrix.map((row) => {
      const negRow = new Array<number>(nCols + nFaces);
      for (let c = 0; c < nCols; c++) {
        negRow[c] = -row[colIndices[c]];
      }
      for (let d = 0; d < nFaces; d++) {
        negRow[nCols + d] = dummyCost;
      }
      return negRow;
    });

    if (minMargin <= 0) {
      const cols = linearSumAssignment(costMatrix);
      return simMatrix.map((row, r) => {
        const assignedCol = cols[r];
        const assignedIdx =
          assignedCol >= 0 && assignedCol < nCols ? colIndices[assignedCol] : -1;
        return this.finalizeOutcome(row, assignedIdx, threshold, highThreshold, 0);
      });
    }

    // With minMargin > 0 and !allowDuplicates:
    // 1. Confirm faces iteratively via fixed-point so a valid collision-resolved face is not
    //    penalized by an entry already decisively claimed by another confirmed face at a higher score.
    // 2. If any face is margin-rejected below highThreshold, block that (face, col) edge so it
    //    cannot steal a slot from another clean face, and re-solve Hungarian.
    const maxRetries = Math.min(nFaces * 2, 16);
    let finalAssignedIndices = new Array<number>(nFaces).fill(-1);
    let finalConfirmedScores = new Map<number, number>();

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const cols = linearSumAssignment(costMatrix);
      const assignedIndices = cols.map((c) => (c >= 0 && c < nCols ? colIndices[c] : -1));

      const confirmedScores = new Map<number, number>();
      const confirmedFaces = new Set<number>();
      let changed = true;
      while (changed) {
        changed = false;
        for (let r = 0; r < nFaces; r++) {
          if (confirmedFaces.has(r)) continue;
          const idx = assignedIndices[r];
          if (idx < 0) continue;
          const score = simMatrix[r][idx];
          if (!Number.isFinite(score) || score < threshold) continue;
          const secondScore = this.findSecondDistinctScore(simMatrix[r], idx, confirmedScores);
          if (score >= highThreshold || score - secondScore >= minMargin) {
            confirmedFaces.add(r);
            confirmedScores.set(idx, score);
            changed = true;
          }
        }
      }

      const rejected: Array<{ row: number; col: number }> = [];
      for (let r = 0; r < nFaces; r++) {
        const idx = assignedIndices[r];
        if (idx < 0 || confirmedFaces.has(r)) continue;
        const score = simMatrix[r][idx];
        if (Number.isFinite(score) && score >= threshold) {
          rejected.push({ row: r, col: cols[r] });
        }
      }

      finalAssignedIndices = assignedIndices;
      finalConfirmedScores = confirmedScores;

      if (rejected.length === 0 || attempt === maxRetries) {
        break;
      }

      // Disallow margin-rejected (face, col) assignments (cost worse than dummy) and re-solve
      for (const { row, col } of rejected) {
        costMatrix[row][col] = dummyCost + 1;
      }
    }

    return simMatrix.map((row, r) =>
      this.finalizeOutcome(
        row,
        finalAssignedIndices[r],
        threshold,
        highThreshold,
        minMargin,
        finalConfirmedScores
      )
    );
  }
}

export interface CrossGroupFallbackOptions {
  threshold: number;
  highThreshold: number;
  allowDuplicates: boolean;
  fallbackThreshold?: number;
  fallbackHighThreshold?: number;
  fallbackMinMargin?: number;
  /** Minimum score advantage required for a cross-group idol to override a weaker primary-group match. */
  overrideMargin?: number;
}

/**
 * Stage 2 helper: given already-computed Stage 1 `primaryMatches`, evaluate eligible
 * faces against the remaining groups in `allEntries` using stricter thresholds,
 * Top-K pruning, and margin guards:
 * - Unmatched faces (`member === null`) adopt a valid cross-group match (`>= fallbackThreshold`).
 * - Weaker primary-group matches (e.g. a guest idol falsely scoring ~0.40 on a host-group member)
 *   are overridden ONLY when a distinct cross-group idol wins decisively
 *   (`>= fallbackHighThreshold` AND `>= primary.score + overrideMargin`).
 * - Un-overridable strong Stage 1 faces are excluded from Stage 2 Hungarian so they can never
 *   steal a guest idol's slot.
 * - If a guest idol had temporarily stolen a host-group slot in Stage 1, remaining non-locked
 *   faces (including soft rescues below `fallbackHighThreshold`) are re-matched against
 *   `primaryEntries` so the true host member reclaims their slot, while preserving Stage 2
 *   `topCandidates` for any face that remains unmatched.
 */
export function applyCrossGroupFallback(
  embeddings: readonly Float32Array[],
  primaryMatches: readonly MultiGroupMatchOutcome[],
  primaryEntries: readonly MultiGroupEntry[],
  allEntries: readonly MultiGroupEntry[],
  options: CrossGroupFallbackOptions
): { matches: MultiGroupMatchOutcome[]; crossGroupHits: number } {
  const matches = primaryMatches.slice();
  if (embeddings.length === 0 || allEntries.length === 0) {
    return { matches, crossGroupHits: 0 };
  }

  const primaryGroupIds = new Set(primaryEntries.map((e) => e.groupId));
  const fallbackEntries = allEntries.filter((e) => !primaryGroupIds.has(e.groupId));
  if (fallbackEntries.length === 0) {
    return { matches, crossGroupHits: 0 };
  }

  const fallbackThreshold = options.fallbackThreshold ?? Math.max(options.threshold + 0.12, 0.42);
  const fallbackHighThreshold =
    options.fallbackHighThreshold ?? Math.max(options.highThreshold + 0.10, 0.50);
  const fallbackMinMargin = options.fallbackMinMargin ?? 0.05;
  const overrideMargin = options.overrideMargin ?? 0.12;

  const fallbackMatcher = new MultiGroupMatcher(fallbackEntries);

  const primaryEntryByKey = new Map<string, MultiGroupEntry>();
  for (const e of primaryEntries) {
    primaryEntryByKey.set(`${e.groupId}::${e.member}`, {
      groupId: e.groupId,
      member: e.member,
      centroid: l2Normalize(e.centroid),
      ...(e.canonicalId ? { canonicalId: e.canonicalId } : {}),
    });
  }
  const fallbackEntryByKey = new Map<string, MultiGroupEntry>();
  for (const e of fallbackMatcher.entries) {
    fallbackEntryByKey.set(`${e.groupId}::${e.member}`, e);
  }

  // Only feed eligible faces into Stage 2 Hungarian so strong Stage 1 host faces can never
  // steal guest idol slots:
  // - Stage 1 unmatched (`prim.member === null`), OR
  // - Has at least one non-same-person fallback entry >= max(fallbackHighThreshold, prim.score + overrideMargin).
  const normEmbeddings = embeddings.map((e) => l2Normalize(e));
  const candidateIndices: number[] = [];

  for (let i = 0; i < matches.length; i++) {
    const prim = matches[i];
    if (prim.member === null) {
      candidateIndices.push(i);
      continue;
    }

    const requiredScore = Math.max(fallbackHighThreshold, prim.score + overrideMargin);
    if (requiredScore > 1.0) continue;

    const primEntry = prim.groupId
      ? primaryEntryByKey.get(`${prim.groupId}::${prim.member}`)
      : undefined;
    const emb = normEmbeddings[i];
    let canBeOverridden = false;
    for (const fe of fallbackMatcher.entries) {
      if (primEntry && isSamePersonEntry(primEntry, fe)) continue;
      if (cosineDot(emb, fe.centroid) >= requiredScore) {
        canBeOverridden = true;
        break;
      }
    }
    if (canBeOverridden) {
      candidateIndices.push(i);
    }
  }

  if (candidateIndices.length === 0) {
    return { matches, crossGroupHits: 0 };
  }

  // Run Stage 2 Hungarian on eligible candidates. If a primary-matched candidate gets assigned
  // a fallback slot that fails its override bar (or is same-person sub-unit), drop it from
  // Stage 2 candidates and re-run so it never steals that slot from another eligible face.
  let activeCandidates = candidateIndices.slice();
  const fallbackByFace = new Map<number, MultiGroupMatchOutcome>();

  while (activeCandidates.length > 0) {
    const subMatches = fallbackMatcher.matchFaces(
      activeCandidates.map((idx) => embeddings[idx]),
      {
        threshold: fallbackThreshold,
        highThreshold: fallbackHighThreshold,
        allowDuplicates: options.allowDuplicates,
        minMargin: fallbackMinMargin,
        topKPrune: 10,
      }
    );

    if (options.allowDuplicates) {
      for (let k = 0; k < activeCandidates.length; k++) {
        fallbackByFace.set(activeCandidates[k], subMatches[k]);
      }
      break;
    }

    const rejectedStolen: number[] = [];
    for (let k = 0; k < activeCandidates.length; k++) {
      const faceIdx = activeCandidates[k];
      const prim = primaryMatches[faceIdx];
      const fb = subMatches[k];
      if (prim.member !== null && fb.member !== null) {
        const meetsBar =
          fb.groupId !== null &&
          fb.score >= fallbackHighThreshold &&
          fb.score >= prim.score + overrideMargin;
        const primEntry = prim.groupId
          ? primaryEntryByKey.get(`${prim.groupId}::${prim.member}`)
          : undefined;
        const fbEntry = fb.groupId
          ? fallbackEntryByKey.get(`${fb.groupId}::${fb.member}`)
          : undefined;
        const isSamePersonSubUnit =
          primEntry !== undefined &&
          fbEntry !== undefined &&
          isSamePersonEntry(primEntry, fbEntry);
        if (!meetsBar || isSamePersonSubUnit) {
          rejectedStolen.push(faceIdx);
        }
      }
    }

    if (rejectedStolen.length === 0) {
      for (let k = 0; k < activeCandidates.length; k++) {
        fallbackByFace.set(activeCandidates[k], subMatches[k]);
      }
      break;
    }

    const rejectedSet = new Set(rejectedStolen);
    activeCandidates = activeCandidates.filter((idx) => !rejectedSet.has(idx));
  }

  const lockedFallbackIndices = new Set<number>();
  const softRescuedIndices = new Set<number>();
  let freedPrimarySlot = false;
  let crossGroupHits = 0;

  for (let i = 0; i < matches.length; i++) {
    const prim = matches[i];
    const fb = fallbackByFace.get(i);
    if (!fb) continue;

    if (prim.member === null) {
      if (fb.member !== null) {
        matches[i] = fb;
        if (fb.score >= fallbackHighThreshold) {
          lockedFallbackIndices.add(i);
        } else {
          softRescuedIndices.add(i);
        }
        crossGroupHits++;
      } else if (
        fb.topCandidates.length > 0 &&
        (prim.topCandidates.length === 0 ||
          fb.topCandidates[0].score > prim.topCandidates[0].score)
      ) {
        matches[i] = { ...prim, topCandidates: fb.topCandidates };
      }
      continue;
    }

    // Check if a guest idol from another group decisively beats the Stage 1 primary match
    if (
      fb.member !== null &&
      fb.groupId !== null &&
      fb.score >= fallbackHighThreshold &&
      fb.score >= prim.score + overrideMargin
    ) {
      // Never override a primary member with the same person in a sibling sub-unit (e.g. NCT MARK/HAECHAN)
      const primEntry = prim.groupId
        ? primaryEntryByKey.get(`${prim.groupId}::${prim.member}`)
        : undefined;
      const fbEntry = fallbackEntryByKey.get(`${fb.groupId}::${fb.member}`);
      const isSamePersonSubUnit =
        primEntry !== undefined &&
        fbEntry !== undefined &&
        isSamePersonEntry(primEntry, fbEntry);

      if (!isSamePersonSubUnit) {
        matches[i] = fb;
        lockedFallbackIndices.add(i);
        freedPrimarySlot = true;
        crossGroupHits++;
      }
    }
  }

  // If a guest idol had claimed a primary-group slot in Stage 1, re-match remaining faces
  // (including Stage-1-unmatched faces only soft-rescued below fallbackHighThreshold) against
  // primaryEntries so any displaced host member reclaims their true slot.
  if (freedPrimarySlot && !options.allowDuplicates) {
    let reclaimIndices: number[] = [];
    for (let i = 0; i < matches.length; i++) {
      if (!lockedFallbackIndices.has(i)) {
        reclaimIndices.push(i);
      }
    }

    if (reclaimIndices.length > 0) {
      const primaryMatcher = new MultiGroupMatcher(primaryEntries);
      let remMatches: MultiGroupMatchOutcome[] = [];

      while (reclaimIndices.length > 0) {
        remMatches = primaryMatcher.matchFaces(
          reclaimIndices.map((idx) => embeddings[idx]),
          {
            threshold: options.threshold,
            highThreshold: options.highThreshold,
            allowDuplicates: options.allowDuplicates,
          }
        );

        // If a soft-rescued face was assigned a primary slot that is NOT better than its
        // fallback match, drop it from reclamation so it keeps its fallback match without
        // blocking another face from claiming that primary slot.
        const keepFallback: number[] = [];
        for (let k = 0; k < reclaimIndices.length; k++) {
          const faceIdx = reclaimIndices[k];
          const rem = remMatches[k];
          if (
            softRescuedIndices.has(faceIdx) &&
            rem.member !== null &&
            rem.score <= matches[faceIdx].score
          ) {
            keepFallback.push(faceIdx);
          }
        }

        if (keepFallback.length === 0) break;
        const dropSet = new Set(keepFallback);
        reclaimIndices = reclaimIndices.filter((idx) => !dropSet.has(idx));
      }

      for (let k = 0; k < reclaimIndices.length; k++) {
        const faceIdx = reclaimIndices[k];
        const rem = remMatches[k];

        if (softRescuedIndices.has(faceIdx)) {
          if (rem.member !== null && rem.score > matches[faceIdx].score) {
            matches[faceIdx] = rem;
            crossGroupHits = Math.max(0, crossGroupHits - 1);
          }
          continue;
        }

        if (rem.member === null) {
          const fb = fallbackByFace.get(faceIdx);
          if (
            fb &&
            fb.topCandidates.length > 0 &&
            (rem.topCandidates.length === 0 ||
              fb.topCandidates[0].score > rem.topCandidates[0].score)
          ) {
            matches[faceIdx] = { ...rem, topCandidates: fb.topCandidates };
            continue;
          }
        }
        matches[faceIdx] = rem;
      }
    }
  }

  return { matches, crossGroupHits };
}

/**
 * Two-stage matcher:
 * 1. Match all faces against `primaryEntries` (1–4 detected/selected groups) at normal thresholds.
 * 2. Check all faces against remaining groups in `allEntries` to rescue unmatched guest idols
 *    and decisively override misassigned guest idols (e.g. 3-group dance challenge Shorts).
 */
export function matchWithCrossGroupFallback(
  embeddings: readonly Float32Array[],
  primaryEntries: readonly MultiGroupEntry[],
  allEntries: readonly MultiGroupEntry[] | null,
  options: CrossGroupFallbackOptions
): { matches: MultiGroupMatchOutcome[]; crossGroupHits: number } {
  const primaryMatcher = new MultiGroupMatcher(primaryEntries);
  const primaryMatches = primaryMatcher.matchFaces(embeddings, {
    threshold: options.threshold,
    highThreshold: options.highThreshold,
    allowDuplicates: options.allowDuplicates,
  });

  if (!allEntries || allEntries.length === 0) {
    return { matches: primaryMatches, crossGroupHits: 0 };
  }

  return applyCrossGroupFallback(embeddings, primaryMatches, primaryEntries, allEntries, options);
}
