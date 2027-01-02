import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { detectGroupFromTitle, detectGroupsFromTitle } from '../src/shared/groups';
import { linearSumAssignment } from '../src/shared/hungarian';
import {
  applyCrossGroupFallback,
  buildMemberCanonicalId,
  ClosedSetMatcher,
  cosineDot,
  galleryToMultiGroupEntries,
  l2Normalize,
  matchWithCrossGroupFallback,
  MultiGroupMatcher,
  type MultiGroupEntry,
} from '../src/shared/matcher';
import {
  computeInitialPillLeft,
  computePillPlacements,
  type PillLayoutInput,
} from '../src/shared/pillLayout';
import { decodeScrfdOutputs, nms, rgbaToNchwFloat32 } from '../src/shared/scrfd';
import type { DetectedFace } from '../src/shared/scrfd';
import type { GalleryJson, GroupsRegistry } from '../src/shared/types';
import { ARCFACE_DST_112, type Point2D, umeyamaSimilarityMatrix } from '../src/shared/umeyama';

const ROOT = resolve(__dirname, '../..');
const FIXTURE_PATH = resolve(__dirname, 'fixtures/ts_parity_fixtures.json');
const EXTENSION_PUBLIC = resolve(ROOT, 'extension/public');
const GALLERY_R50_PATH = resolve(EXTENSION_PUBLIC, 'galleries/illit_r50.json');
const GALLERY_MBF_PATH = resolve(EXTENSION_PUBLIC, 'galleries/illit_mbf.json');
const GROUPS_PATH = resolve(EXTENSION_PUBLIC, 'galleries/groups.json');

function makeZeroScrfdOutputs() {
  // 640x640 -> stride 8 (12800), 16 (3200), 32 (800)
  return {
    s8: new Float32Array(12800),
    s16: new Float32Array(3200),
    s32: new Float32Array(800),
    b8: new Float32Array(12800 * 4),
    b16: new Float32Array(3200 * 4),
    b32: new Float32Array(800 * 4),
    k8: new Float32Array(12800 * 10),
    k16: new Float32Array(3200 * 10),
    k32: new Float32Array(800 * 10),
  };
}

describe('BiasCheck TS <-> Python Phase 0 Numeric Parity', () => {
  const fixture = JSON.parse(readFileSync(FIXTURE_PATH, 'utf-8'));

  it('Umeyama 5-point similarity matrix matches Python OpenCV/SVD within 1e-4', () => {
    const M = umeyamaSimilarityMatrix(fixture.umeyama.src, ARCFACE_DST_112);
    const expected: number[][] = fixture.umeyama.matrix;
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 3; c++) {
        expect(Math.abs(M[r][c] - expected[r][c])).toBeLessThan(1e-4);
      }
    }
  });

  it('Umeyama handles rotated, reflected, collinear, degenerate, antisymmetric, and NaN inputs safely', () => {
    // 1. Known 90-degree rotation + scale 2 + translation (10, -5)
    const rotatedSrc: Point2D[] = ARCFACE_DST_112.map(([x, y]) => [-2 * y + 10, 2 * x - 5]);
    const mRot = umeyamaSimilarityMatrix(rotatedSrc, ARCFACE_DST_112);
    for (let i = 0; i < ARCFACE_DST_112.length; i++) {
      const [sx, sy] = rotatedSrc[i];
      const px = mRot[0][0] * sx + mRot[0][1] * sy + mRot[0][2];
      const py = mRot[1][0] * sx + mRot[1][1] * sy + mRot[1][2];
      expect(px).toBeCloseTo(ARCFACE_DST_112[i][0], 4);
      expect(py).toBeCloseTo(ARCFACE_DST_112[i][1], 4);
    }

    // 2. Reflected points must still yield orientation-preserving similarity (det = a^2 + b^2 > 0)
    const reflectedSrc: Point2D[] = ARCFACE_DST_112.map(([x, y]) => [112 - x, y]);
    const mRef = umeyamaSimilarityMatrix(reflectedSrc, ARCFACE_DST_112);
    const detRef = mRef[0][0] * mRef[1][1] - mRef[0][1] * mRef[1][0];
    expect(Number.isFinite(detRef)).toBe(true);
    expect(detRef).toBeGreaterThan(0);

    // 3. Collinear points (rank-1) remain finite and non-singular
    const collinearSrc: Point2D[] = [
      [10, 10],
      [20, 20],
      [30, 30],
      [40, 40],
      [50, 50],
    ];
    const mCol = umeyamaSimilarityMatrix(collinearSrc, ARCFACE_DST_112);
    for (const row of mCol) {
      for (const v of row) expect(Number.isFinite(v)).toBe(true);
    }
    expect(mCol[0][0] * mCol[1][1] - mCol[0][1] * mCol[1][0]).toBeGreaterThan(0);

    // 4. Coincident points (varSrc === 0) fall back to identity
    const identicalSrc: Point2D[] = Array.from({ length: 5 }, () => [50, 50]);
    expect(umeyamaSimilarityMatrix(identicalSrc, ARCFACE_DST_112)).toEqual([
      [1, 0, 0],
      [0, 1, 0],
    ]);

    // 5. Antisymmetric degeneracy (numA === 0 && numB === 0) falls back to identity instead of singular [[0,0,tx],[0,0,ty]]
    const antiSrc: Point2D[] = [
      [-1, 0],
      [1, 0],
      [0, 0],
    ];
    const antiDst: Point2D[] = [
      [0, 1],
      [0, 1],
      [0, -2],
    ];
    expect(umeyamaSimilarityMatrix(antiSrc, antiDst)).toEqual([
      [1, 0, 0],
      [0, 1, 0],
    ]);

    // 6. NaN / Infinity landmarks fall back to identity safely
    const nanSrc: Point2D[] = [
      [NaN, 10],
      [20, 30],
      [40, 50],
      [60, 70],
      [80, 90],
    ];
    expect(umeyamaSimilarityMatrix(nanSrc, ARCFACE_DST_112)).toEqual([
      [1, 0, 0],
      [0, 1, 0],
    ]);
    const infSrc: Point2D[] = [
      [Infinity, 10],
      [20, 30],
      [40, 50],
      [60, 70],
      [80, 90],
    ];
    expect(umeyamaSimilarityMatrix(infSrc, ARCFACE_DST_112)).toEqual([
      [1, 0, 0],
      [0, 1, 0],
    ]);
  });

  it('Hungarian dummy-column matcher matches Python scipy linear_sum_assignment', () => {
    const members: string[] = fixture.hungarian.members;
    const dummyGallery: GalleryJson = {
      groupId: 'illit',
      dim: 512,
      members: Object.fromEntries(members.map((m) => [m, new Array(512).fill(0)])),
    };
    const matcher = new ClosedSetMatcher(dummyGallery);
    const res = matcher.matchFromSimilarityMatrix(
      fixture.hungarian.sim_matrix,
      fixture.hungarian.threshold,
      0.40,
      false
    );
    expect(res.map((r) => r.member)).toEqual(fixture.hungarian.expected);
    // Face 2 (< 0.30) must be unknown and not steal any slot
    expect(res[2].confidence).toBe('unknown');
    // Face 1 (0.58 YUNAH, 0.55 MINJU) must be assigned MINJU because Face 0 has 0.62 YUNAH
    expect(res[0].member).toBe('YUNAH');
    expect(res[1].member).toBe('MINJU');
  });

  it('Hungarian & matcher handle 0, 1, 24+ faces (tripleS + dancers), 0 members, exact threshold ties, and topCandidates inclusion', () => {
    const makeGallery = (names: string[]): GalleryJson => ({
      groupId: 'test',
      dim: 4,
      members: Object.fromEntries(names.map((m) => [m, [1, 0, 0, 0]])),
    });

    // 0 faces
    const m5 = new ClosedSetMatcher(makeGallery(['A', 'B', 'C', 'D', 'E']));
    expect(m5.matchFromSimilarityMatrix([], 0.3, 0.4, false)).toEqual([]);

    // 0-member gallery
    const m0 = new ClosedSetMatcher(makeGallery([]));
    const res0 = m0.matchFromSimilarityMatrix([[], []], 0.3, 0.4, false);
    expect(res0).toHaveLength(2);
    expect(res0.every((r) => r.member === null && r.confidence === 'unknown')).toBe(true);

    // 1 face at exact threshold === 0.30 must deterministically assign (not tie with dummy)
    const exactTie = m5.matchFromSimilarityMatrix([[0.30, 0.1, 0.1, 0.1, 0.1]], 0.30, 0.40, false);
    expect(exactTie[0].member).toBe('A');
    expect(exactTie[0].confidence).toBe('medium');

    // 24 members + 30 faces (24 real members + 6 backup dancers where nFaces > nMembers)
    const names24 = Array.from({ length: 24 }, (_, i) => `S${i + 1}`);
    const m24 = new ClosedSetMatcher(makeGallery(names24));
    const sim30: number[][] = [];
    for (let f = 0; f < 30; f++) {
      const row = new Array<number>(24).fill(0.1);
      if (f < 24) {
        row[f] = 0.75;
      }
      sim30.push(row);
    }
    const res30 = m24.matchFromSimilarityMatrix(sim30, 0.30, 0.40, false);
    expect(res30).toHaveLength(30);
    for (let f = 0; f < 24; f++) {
      expect(res30[f].member).toBe(`S${f + 1}`);
      expect(res30[f].confidence).toBe('high');
    }
    for (let f = 24; f < 30; f++) {
      expect(res30[f].member).toBeNull();
      expect(res30[f].confidence).toBe('unknown');
    }

    // Hungarian-assigned member scoring below top-3 must still appear in topCandidates
    const simBelowTop3 = [
      [0.95, 0.10, 0.10, 0.10, 0.10],
      [0.10, 0.95, 0.10, 0.10, 0.10],
      [0.10, 0.10, 0.95, 0.10, 0.10],
      // Face 3 scores highest for A/B/C, 4th for D (0.45), which Hungarian must assign
      [0.80, 0.75, 0.70, 0.45, 0.10],
    ];
    const resBelowTop3 = m5.matchFromSimilarityMatrix(simBelowTop3, 0.30, 0.40, false);
    expect(resBelowTop3[3].member).toBe('D');
    expect(resBelowTop3[3].topCandidates.some((c) => c.member === 'D')).toBe(true);
    expect(resBelowTop3[3].topCandidates.length).toBeLessThanOrEqual(3);
  });

  it('linearSumAssignment rejects NaN/Infinity without hanging, and l2Normalize/cosineDot enforce safety & immutability', () => {
    expect(() =>
      linearSumAssignment([
        [0.5, NaN],
        [0.2, 0.3],
      ])
    ).toThrow(/Non-finite/i);
    expect(() =>
      linearSumAssignment([
        [Infinity, 0.1],
        [0.2, 0.3],
      ])
    ).toThrow(/Non-finite/i);
    expect(() =>
      linearSumAssignment([
        [-Infinity, 0.1],
        [0.2, 0.3],
      ])
    ).toThrow(/Non-finite/i);

    // cosineDot rejects mismatched lengths
    expect(() => cosineDot(new Float32Array([1, 0]), new Float32Array([1, 0, 0]))).toThrow(
      /dimension mismatch/i
    );

    // l2Normalize zero vector returns a fresh Float32Array copy (immutability)
    const zero = new Float32Array([0, 0, 0, 0]);
    const normZero = l2Normalize(zero);
    expect(normZero).not.toBe(zero);
    zero[0] = 99;
    expect(normZero[0]).toBe(0);

    // l2Normalize non-finite vector returns a fresh finite zero Float32Array
    const bad = new Float32Array([1, NaN, 2, Infinity]);
    const normBad = l2Normalize(bad);
    expect(normBad).not.toBe(bad);
    expect(Array.from(normBad)).toEqual([0, 0, 0, 0]);

    // l2Normalize normal vector produces unit norm and fresh copy
    const v = new Float32Array([3, 4]);
    const nv = l2Normalize(v);
    expect(nv).not.toBe(v);
    expect(nv[0]).toBeCloseTo(0.6, 5);
    expect(nv[1]).toBeCloseTo(0.8, 5);
  });

  it('allowDuplicates mode permits same member twice (split-screen Reaction videos)', () => {
    const members = ['YUNAH', 'MINJU', 'MOKA', 'WONHEE', 'IROHA'];
    const dummyGallery: GalleryJson = {
      groupId: 'illit',
      dim: 512,
      members: Object.fromEntries(members.map((m) => [m, new Array(512).fill(0)])),
    };
    const matcher = new ClosedSetMatcher(dummyGallery);
    const sim = [
      [0.65, 0.20, 0.10, 0.10, 0.10],
      [0.58, 0.22, 0.10, 0.10, 0.10],
    ];
    const strict = matcher.matchFromSimilarityMatrix(sim, 0.30, 0.40, false);
    expect(strict[0].member).toBe('YUNAH');
    expect(strict[1].member).toBeNull();

    const dup = matcher.matchFromSimilarityMatrix(sim, 0.30, 0.40, true);
    expect(dup[0].member).toBe('YUNAH');
    expect(dup[1].member).toBe('YUNAH');
  });

  it('Exported ILLIT HD and Lite galleries are valid 512-dim unit vectors', () => {
    for (const p of [GALLERY_R50_PATH, GALLERY_MBF_PATH]) {
      const g: GalleryJson = JSON.parse(readFileSync(p, 'utf-8'));
      expect(g.groupId).toBe('illit');
      expect(g.dim).toBe(512);
      expect(Object.keys(g.members)).toEqual(['YUNAH', 'MINJU', 'MOKA', 'WONHEE', 'IROHA']);
      for (const vec of Object.values(g.members)) {
        expect(vec.length).toBe(512);
        const norm = Math.sqrt(vec.reduce((acc, v) => acc + v * v, 0));
        expect(norm).toBeCloseTo(1.0, 4);
      }
    }
  });

  it('All 51 groups and 102 HD/Lite gallery JSONs pass full structural and unit-norm integrity', () => {
    const registry: GroupsRegistry = JSON.parse(readFileSync(GROUPS_PATH, 'utf-8'));
    expect(registry.groups.length).toBe(51);

    const seenIds = new Set<string>();
    let totalGalleryFiles = 0;

    for (const group of registry.groups) {
      expect(seenIds.has(group.id)).toBe(false);
      seenIds.add(group.id);
      const expectedMembers = group.members.map((m) => m.stageName);
      expect(expectedMembers.length).toBeGreaterThan(0);

      for (const tier of ['hd', 'lite'] as const) {
        const galleryPath = resolve(EXTENSION_PUBLIC, group.galleries[tier]);
        expect(existsSync(galleryPath)).toBe(true);
        totalGalleryFiles++;

        const g: GalleryJson = JSON.parse(readFileSync(galleryPath, 'utf-8'));
        expect(g.groupId).toBe(group.id);
        expect(g.dim).toBe(512);
        expect(Object.keys(g.members)).toEqual(expectedMembers);

        for (const vec of Object.values(g.members)) {
          expect(vec.length).toBe(512);
          let sumSq = 0;
          for (let i = 0; i < vec.length; i++) {
            expect(Number.isFinite(vec[i])).toBe(true);
            sumSq += vec[i] * vec[i];
          }
          expect(Math.abs(Math.sqrt(sumSq) - 1.0)).toBeLessThan(1e-3);
        }
      }
    }

    expect(totalGalleryFiles).toBe(102);
  });

  it('YouTube title auto-detector handles multi-group EN/KR/JP, song context, and word-boundary safety', () => {
    const registry: GroupsRegistry = JSON.parse(readFileSync(GROUPS_PATH, 'utf-8'));
    expect(detectGroupFromTitle("[MPD직캠] 아일릿 원희 직캠 4K 'Magnetic'", registry)?.id).toBe('illit');
    expect(detectGroupFromTitle("ILLIT 'Cherish (My Love)' Official MV", registry)?.id).toBe('illit');
    expect(detectGroupFromTitle("アイリット Magnetic パフォーマンス", registry)?.id).toBe('illit');
    expect(detectGroupFromTitle("Lucky Girl Syndrome 4K Stage", registry)?.id).toBe('illit');
    expect(detectGroupFromTitle("[얼빡직캠 4K] 아이브 장원영 '해야 (HEYA)'", registry)?.id).toBe('ive');
    expect(detectGroupFromTitle("IVE 'REBEL HEART' Official MV", registry)?.id).toBe('ive');
    expect(detectGroupFromTitle("[페이스캠4K] 튜이드 서희 'SUN KISS' (TUIDE SEOHEE)", registry)?.id).toBe('tuide');
    expect(detectGroupFromTitle("TUIDE 'SUN KISS' Studio Choom 4K", registry)?.id).toBe('tuide');
    expect(detectGroupFromTitle('TWICE "Strategy" M/V', registry)?.id).toBe('twice');
    expect(detectGroupFromTitle("BTS (방탄소년단) 'Dynamite'", registry)?.id).toBe('bts');
    expect(detectGroupFromTitle("Red Velvet 'Psycho' Official MV", registry)?.id).toBe('red_velvet');
    expect(detectGroupFromTitle("STAYC 'ASAP' MV", registry)?.id).toBe('stayc');
    expect(detectGroupFromTitle('[직캠] 에스파 넥스트 레벨', registry)?.id).toBe('aespa');
  });

  it('YouTube title auto-detector recognizes all 51 groups cleanly in realistic K-Pop titles', () => {
    const registry: GroupsRegistry = JSON.parse(readFileSync(GROUPS_PATH, 'utf-8'));
    for (const group of registry.groups) {
      const enTitle = `${group.displayName} Official MV`;
      expect(detectGroupFromTitle(enTitle, registry)?.id, `EN title "${enTitle}"`).toBe(group.id);

      const krKeyword = group.keywords.find((kw) => /[가-힣]/.test(kw));
      if (krKeyword) {
        const krTitle = `[MPD직캠] ${krKeyword} 무대 4K`;
        expect(detectGroupFromTitle(krTitle, registry)?.id, `KR title "${krTitle}"`).toBe(
          group.id
        );
      }
    }
  });

  it('YouTube title auto-detector rejects non-K-Pop false positives, substring traps, and exact ties', () => {
    const registry: GroupsRegistry = JSON.parse(readFileSync(GROUPS_PATH, 'utf-8'));

    const nonKpopTitles = [
      'Random Cooking Tutorial 4K',
      'Live Five Minute Drive & Give Away',
      'Red Velvet Cake Recipe',
      'Twice a Day Workout',
      'Behind The Scenes (BTS) Documentary',
      'TWS Earbuds Review',
      'QWER Mechanical Keyboard',
      'Kepler Telescope NASA Documentary',
      'Treasure Hunt in Minecraft',
      'How to open .txt files',
      'Official Trailer - Crazy Rich Asians',
      'Daft Punk - One More Time (Official Video)',
      'Easy Pasta Recipe - Official',
      'Butter Chicken Recipe - Official',
      'Work From Home Official',
      'Focus Mode Official Tutorial',
      'Hello World Python Official Tutorial',
      'GPT-5 Official Launch Stage Demo',
      'Electromagnetic Field Physics Lecture',
      'Psychology 101 Lecture',
      'Kevin & Eric Podcast',
      'Mark & Johnny Podcast',
      'Lisa & Rose Garden Tour',
      'Jake & Jay Interview',
      'Joy & Wendy Cooking Show',
      '오늘 저녁 맛있지',
      '게임 레벨업 공략',
      '우리 아이들 주말 브이로그',
      '마녀배달부 키키 OST',
    ];

    for (const title of nonKpopTitles) {
      expect(detectGroupFromTitle(title, registry), `Expected null for "${title}"`).toBeNull();
    }

    // Synthetic tie-break & specificity checks (independent of groups.json pruning)
    const syntheticRegistry: GroupsRegistry = {
      version: 1,
      groups: [
        {
          id: 'group_a',
          displayName: 'GroupA',
          koreanName: '그룹에이',
          keywords: ['groupa'],
          songKeywords: ['deja vu', 'crazy', 'baddie', 'hot'],
          galleries: { hd: 'a_r50.json', lite: 'a_mbf.json' },
          members: [],
        },
        {
          id: 'group_b',
          displayName: 'GroupB',
          koreanName: '그룹비',
          keywords: ['groupb'],
          songKeywords: ['deja vu', 'crazy form', '2 baddies', 'hot sauce'],
          galleries: { hd: 'b_r50.json', lite: 'b_mbf.json' },
          members: [],
        },
      ],
    };

    // Exact song tie returns null rather than silently favoring registry order
    expect(detectGroupFromTitle('Deja Vu Official MV', syntheticRegistry)).toBeNull();
    // Multi-word / longer song beats shorter single-word song
    expect(detectGroupFromTitle('Crazy Form Official MV', syntheticRegistry)?.id).toBe('group_b');
    expect(detectGroupFromTitle('Hot Sauce Official MV', syntheticRegistry)?.id).toBe('group_b');
    // Word boundary prevents "baddie" from substring-matching "2 baddies"
    expect(detectGroupFromTitle('2 Baddies Official MV', syntheticRegistry)?.id).toBe('group_b');
  });

  it('YouTube Shorts auto-detector handles hashtags, @handles, sound attribution, and K-Pop Shorts terms without false positives', () => {
    const registry: GroupsRegistry = JSON.parse(readFileSync(GROUPS_PATH, 'utf-8'));

    // Shorts K-Pop challenge terms corroborate ambiguous group keywords
    expect(detectGroupFromTitle('TWICE 챌린지 🎀', registry)?.id).toBe('twice');
    expect(detectGroupFromTitle('TXT Dance Challenge 🔥', registry)?.id).toBe('txt');
    expect(detectGroupFromTitle('STAYC 비하인드 🫶', registry)?.id).toBe('stayc');
    expect(detectGroupFromTitle('Magnetic 챌린지', registry)?.id).toBe('illit');

    // Underscore-separated & compact hashtags / @handles
    expect(detectGroupFromTitle('POV ✨', registry, '@LE_SSERAFIM')?.id).toBe('le_sserafim');
    expect(detectGroupFromTitle('Dance break', registry, '', '#Stray_Kids #SKZ')?.id).toBe(
      'stray_kids'
    );
    expect(detectGroupFromTitle('New vibe', registry, '', '#alldayproject')?.id).toBe(
      'allday_project'
    );

    // Emoji-only Shorts on official group channels (even with ambiguous group names)
    expect(detectGroupFromTitle('🎀✨', registry, '@TWICE')?.id).toBe('twice');
    expect(detectGroupFromTitle('🔥', registry, '@TXT_bighit')?.id).toBe('txt');
    expect(detectGroupFromTitle('💫', registry, '@STAYC_official')?.id).toBe('stayc');
    expect(detectGroupFromTitle('👑', registry, '@weareoneEXO')?.id).toBe('exo');
    expect(detectGroupFromTitle('💙', registry, '@TWS_PLEDIS')?.id).toBe('tws');

    // Minimal title with Shorts sound/audio attribution passed via extraContext
    expect(
      detectGroupFromTitle('cute moment 🥹', registry, 'Random Fan', 'Original sound - Magnetic ILLIT')
        ?.id
    ).toBe('illit');

    // Non-K-Pop Shorts with #shorts or generic words must still return null
    const nonKpopShorts = [
      'Twice a Day Workout #shorts',
      'Behind The Scenes (BTS) #shorts',
      'Red Velvet Cake Recipe #shorts',
      'TWS Earbuds Unboxing #shorts',
      '24 Hour Treasure Hunt Challenge #shorts',
    ];
    for (const title of nonKpopShorts) {
      expect(detectGroupFromTitle(title, registry), `Expected null for "${title}"`).toBeNull();
    }
  });

  it('detectGroupsFromTitle extracts 2–3+ groups on cross-group Cha videos while keeping single-group and song-tie precision', () => {
    const registry: GroupsRegistry = JSON.parse(readFileSync(GROUPS_PATH, 'utf-8'));

    // 3-group dance challenge Shorts
    const threeGroups = detectGroupsFromTitle('#ILLIT #IVE #aespa 챌린지', registry).map(
      (g) => g.id
    );
    expect(new Set(threeGroups)).toEqual(new Set(['illit', 'ive', 'aespa']));

    // 3-group challenge mixing ambiguous ASCII group names (TWICE, TXT) + ITZY
    const threeMixed = detectGroupsFromTitle('TWICE x TXT x ITZY 챌린지', registry).map(
      (g) => g.id
    );
    expect(new Set(threeMixed)).toEqual(new Set(['twice', 'txt', 'itzy']));

    // Cross-group Korean member pairs
    const memberPairs = detectGroupsFromTitle('민주 원희 x 카리나 윈터 챌린지', registry).map(
      (g) => g.id
    );
    expect(new Set(memberPairs)).toEqual(new Set(['illit', 'aespa']));

    // Incidental ambiguous Korean word ("레벨") must NOT pollute aespa into multi-group
    expect(detectGroupsFromTitle('[직캠] 에스파 넥스트 레벨', registry).map((g) => g.id)).toEqual([
      'aespa',
    ]);

    // English member-pair Cha with K-Pop context detects both groups
    const enMemberPairs = detectGroupsFromTitle(
      'MINJU WONHEE x KARINA WINTER Dance Challenge',
      registry
    ).map((g) => g.id);
    expect(new Set(enMemberPairs)).toEqual(new Set(['illit', 'aespa']));

    // Higher-scoring group is NOT dropped by incidental "(BTS)" or "Behind The Scenes"
    expect(
      detectGroupsFromTitle('BLACKPINK Pink Venom MV - BTS (Behind The Scenes)', registry).map(
        (g) => g.id
      )
    ).toEqual(['blackpink']);
    expect(
      detectGroupsFromTitle('Supernova Official MV (BTS)', registry).map((g) => g.id)
    ).toEqual(['aespa']);
    expect(
      detectGroupsFromTitle('KARINA WINTER Next Level Official Stage (BTS)', registry).map(
        (g) => g.id
      )
    ).toEqual(['aespa']);

    // Compact tags with trailing emoji, single-word official tags, extraContext @handle, and host priority
    expect(
      detectGroupsFromTitle('New vibe', registry, '', '#alldayproject🔥').map((g) => g.id)
    ).toEqual(['allday_project']);
    expect(
      detectGroupsFromTitle('Challenge', registry, '', '#ENHYPENofficial').map((g) => g.id)
    ).toEqual(['enhypen']);
    expect(
      detectGroupsFromTitle('🔥', registry, 'SM Channel', '@weareoneEXO').map((g) => g.id)
    ).toEqual(['exo']);
    const hostPrioritized = detectGroupsFromTitle(
      'Dance Challenge',
      registry,
      '@SEVENTEEN',
      '#TWICE #ITZY #NMIXX #aespa #ILLIT',
      4
    ).map((g) => g.id);
    expect(hostPrioritized).toHaveLength(4);
    expect(hostPrioritized[0]).toBe('seventeen');

    // Non-K-Pop titles with common English words return []
    const extraNonKpop = [
      'How to Kickflip in 5 Minutes',
      'Ive never seen anything like this #shorts',
      'Trying on New Jeans Haul',
      'Twice a Day Workout #shorts',
      'Behind The Scenes (BTS) #shorts',
    ];
    for (const title of extraNonKpop) {
      expect(detectGroupsFromTitle(title, registry), `Expected [] for "${title}"`).toEqual([]);
    }

    // All 51 groups still detected via production detectGroupsFromTitle
    for (const group of registry.groups) {
      const enIds = detectGroupsFromTitle(`${group.displayName} Official MV`, registry).map(
        (g) => g.id
      );
      expect(enIds, `EN title for ${group.id}`).toContain(group.id);
    }

    // Ambiguous song-only tie still returns empty array
    const syntheticRegistry: GroupsRegistry = {
      version: 1,
      groups: [
        {
          id: 'group_a',
          displayName: 'GroupA',
          koreanName: '그룹에이',
          keywords: ['groupa'],
          songKeywords: ['deja vu'],
          galleries: { hd: 'a_r50.json', lite: 'a_mbf.json' },
          members: [],
        },
        {
          id: 'group_b',
          displayName: 'GroupB',
          koreanName: '그룹비',
          keywords: ['groupb'],
          songKeywords: ['deja vu'],
          galleries: { hd: 'b_r50.json', lite: 'b_mbf.json' },
          members: [],
        },
      ],
    };
    expect(detectGroupsFromTitle('Deja Vu Official MV', syntheticRegistry)).toEqual([]);
  });

  it('MultiGroupMatcher & cross-group fallback resolve 3-group Cha, duplicate stageNames, HAECHAN/MARK sub-units, slot-stealing, reclamation, and margin guards', () => {
    const registry: GroupsRegistry = JSON.parse(readFileSync(GROUPS_PATH, 'utf-8'));
    const allEntries: MultiGroupEntry[] = [];
    const byKey = new Map<string, Float32Array>();

    for (const g of registry.groups) {
      const gal: GalleryJson = JSON.parse(
        readFileSync(resolve(EXTENSION_PUBLIC, g.galleries.hd), 'utf-8')
      );
      const entries = galleryToMultiGroupEntries(gal, g);
      for (const e of entries) {
        allEntries.push(e);
        byKey.set(`${e.groupId}::${e.member}`, e.centroid);
      }
    }

    // 0. Canonical IDs link NCT sub-unit MARK & HAECHAN without colliding NMIXX/tripleS JIWOO
    const dreamHaechanEntry = allEntries.find(
      (e) => e.groupId === 'nct_dream' && e.member === 'HAECHAN'
    )!;
    const nct127HaechanEntry = allEntries.find(
      (e) => e.groupId === 'nct_127' && e.member === 'HAECHAN'
    )!;
    expect(dreamHaechanEntry.canonicalId).toBe(nct127HaechanEntry.canonicalId);
    const nmixxJiwooEntry = allEntries.find(
      (e) => e.groupId === 'nmixx' && e.member === 'JIWOO'
    )!;
    const triplesJiwooEntry = allEntries.find(
      (e) => e.groupId === 'triples' && e.member === 'JIWOO'
    )!;
    expect(nmixxJiwooEntry.canonicalId).not.toBe(triplesJiwooEntry.canonicalId);

    // 1. Duplicate stage names in same frame (IVE YUJIN + Kep1er YUJIN) never collide
    const iveYujin = byKey.get('ive::YUJIN')!;
    const kep1erYujin = byKey.get('kep1er::YUJIN')!;
    const dupEntries = allEntries.filter((e) => e.groupId === 'ive' || e.groupId === 'kep1er');
    const dupRes = new MultiGroupMatcher(dupEntries).matchFaces([iveYujin, kep1erYujin]);
    expect(dupRes[0]).toMatchObject({ groupId: 'ive', member: 'YUJIN', confidence: 'high' });
    expect(dupRes[1]).toMatchObject({ groupId: 'kep1er', member: 'YUJIN', confidence: 'high' });

    // 2. 3-group Cha where title only mentions ILLIT -> Stage 1 matches ILLIT WONHEE,
    //    Stage 2 decisive override rescues IVE WONYOUNG & aespa KARINA from all 350 idols
    const illitEntries = allEntries.filter((e) => e.groupId === 'illit');
    const wonhee = byKey.get('illit::WONHEE')!;
    const wonyoung = byKey.get('ive::WONYOUNG')!;
    const karina = byKey.get('aespa::KARINA')!;
    const chaRes = matchWithCrossGroupFallback(
      [wonhee, wonyoung, karina],
      illitEntries,
      allEntries,
      { threshold: 0.30, highThreshold: 0.40, allowDuplicates: false }
    );
    expect(chaRes.crossGroupHits).toBe(2);
    expect(chaRes.matches[0]).toMatchObject({ groupId: 'illit', member: 'WONHEE' });
    expect(chaRes.matches[1]).toMatchObject({ groupId: 'ive', member: 'WONYOUNG' });
    expect(chaRes.matches[2]).toMatchObject({ groupId: 'aespa', member: 'KARINA' });

    // 3. Non-tautological HAECHAN midpoint query (dot(dream)≈0.46, dot(127)≈0.45, margin<0.05)
    //    must NOT be rejected by minMargin thanks to canonicalId sub-unit matching
    const midpointDir = l2Normalize(
      new Float32Array(
        dreamHaechanEntry.centroid.map((v, i) => 0.51 * v + 0.49 * nct127HaechanEntry.centroid[i])
      )
    );
    // Blend with an orthogonal noise direction so dot(dream) ≈ 0.465 (< highThreshold 0.48)
    const orth = new Float32Array(512);
    orth[0] = 1;
    const proj = cosineDot(orth, midpointDir);
    for (let i = 0; i < 512; i++) orth[i] -= proj * midpointDir[i];
    const orthUnit = l2Normalize(orth);
    const curDotDream = cosineDot(midpointDir, dreamHaechanEntry.centroid);
    const alpha = 0.465 / curDotDream;
    const beta = Math.sqrt(Math.max(0, 1 - alpha * alpha));
    const haechanQuery = l2Normalize(
      new Float32Array(midpointDir.map((v, i) => alpha * v + beta * orthUnit[i]))
    );
    const haechanAllRes = new MultiGroupMatcher(allEntries).matchFaces([haechanQuery], {
      threshold: 0.40,
      highThreshold: 0.48,
      minMargin: 0.05,
      topKPrune: 10,
    });
    expect(haechanAllRes[0].member).toBe('HAECHAN');

    // Stage 2 sub-unit guard: primary nct_dream::HAECHAN is NOT overridden to nct_127::HAECHAN
    const nctDreamEntries = allEntries.filter((e) => e.groupId === 'nct_dream');
    const haechanStage2 = matchWithCrossGroupFallback(
      [nct127HaechanEntry.centroid],
      nctDreamEntries,
      allEntries,
      { threshold: 0.30, highThreshold: 0.40, allowDuplicates: false }
    );
    expect(haechanStage2.crossGroupHits).toBe(0);
    expect(haechanStage2.matches[0]).toMatchObject({ groupId: 'nct_dream', member: 'HAECHAN' });

    // 4. Stage 2 slot-stealing prevention: strong host F0 cannot steal guest G1 from real guest F1
    const hostEntries: MultiGroupEntry[] = [
      { groupId: 'host', member: 'H1', centroid: new Float32Array([1, 0, 0, 0]) },
    ];
    const guestEntries: MultiGroupEntry[] = [
      ...hostEntries,
      { groupId: 'guest', member: 'G1', centroid: new Float32Array([0, 1, 0, 0]) },
    ];
    // F0: host=0.72, guest=0.55 (un-overridable since 0.55 < 0.72 + 0.12); F1: host=0.10, guest=0.52
    const f0 = l2Normalize(new Float32Array([0.72, 0.55, Math.sqrt(1 - 0.72 ** 2 - 0.55 ** 2), 0]));
    const f1 = l2Normalize(new Float32Array([0.10, 0.52, 0, Math.sqrt(1 - 0.10 ** 2 - 0.52 ** 2)]));
    const noStealRes = matchWithCrossGroupFallback([f0, f1], hostEntries, guestEntries, {
      threshold: 0.30,
      highThreshold: 0.40,
      allowDuplicates: false,
    });
    expect(noStealRes.crossGroupHits).toBe(1);
    expect(noStealRes.matches[0]).toMatchObject({ groupId: 'host', member: 'H1' });
    expect(noStealRes.matches[1]).toMatchObject({ groupId: 'guest', member: 'G1' });

    // 5. Stage 2 decisive override + host slot reclamation + Stage 2 topCandidates preservation
    const recPrimary: MultiGroupEntry[] = [
      { groupId: 'host', member: 'H1', centroid: new Float32Array([1, 0, 0, 0, 0]) },
    ];
    const recAll: MultiGroupEntry[] = [
      ...recPrimary,
      { groupId: 'guest', member: 'G1', centroid: new Float32Array([0, 1, 0, 0, 0]) },
      { groupId: 'guest2', member: 'G2', centroid: new Float32Array([0, 0, 1, 0, 0]) },
    ];
    // Guest F0 steals H1 in Stage 1 (0.45 > displaced host F1's 0.40), then Stage 2 overrides F0 -> G1 (0.80)
    const guestStealer = l2Normalize(
      new Float32Array([0.45, 0.80, 0, Math.sqrt(1 - 0.45 ** 2 - 0.80 ** 2), 0])
    );
    const displacedHost = l2Normalize(
      new Float32Array([0.40, 0, 0, 0, Math.sqrt(1 - 0.40 ** 2)])
    );
    // Unmatched bystander F2 scores 0.05 on H1, 0.35 on G2 (< 0.42 fallbackThreshold)
    const bystander = l2Normalize(
      new Float32Array([0.05, 0, 0.35, 0, Math.sqrt(1 - 0.05 ** 2 - 0.35 ** 2)])
    );
    const recStage1 = new MultiGroupMatcher(recPrimary).matchFaces(
      [guestStealer, displacedHost, bystander],
      { threshold: 0.30, highThreshold: 0.40, allowDuplicates: false }
    );
    expect(recStage1[0].member).toBe('H1');
    expect(recStage1[1].member).toBeNull();
    const recFinal = applyCrossGroupFallback(
      [guestStealer, displacedHost, bystander],
      recStage1,
      recPrimary,
      recAll,
      { threshold: 0.30, highThreshold: 0.40, allowDuplicates: false }
    );
    expect(recFinal.crossGroupHits).toBe(1);
    expect(recFinal.matches[0]).toMatchObject({ groupId: 'guest', member: 'G1' });
    expect(recFinal.matches[1]).toMatchObject({ groupId: 'host', member: 'H1' });
    expect(recFinal.matches[2].member).toBeNull();
    expect(recFinal.matches[2].topCandidates[0]).toMatchObject({ groupId: 'guest2', member: 'G2' });

    // 6. Post-Hungarian minMargin ignores already-claimed entries & downgrades high-score small-margin to medium
    const marginEntries: MultiGroupEntry[] = [
      { groupId: 'g1', member: 'A', centroid: new Float32Array([1, 0, 0, 0]) },
      { groupId: 'g2', member: 'B', centroid: new Float32Array([0, 1, 0, 0]) },
      { groupId: 'g3', member: 'C', centroid: new Float32Array([0, 0, 1, 0]) },
    ];
    const faceA = l2Normalize(new Float32Array([0.85, 0.10, 0, Math.sqrt(1 - 0.85 ** 2 - 0.10 ** 2)]));
    const faceB = l2Normalize(new Float32Array([0.49, 0.47, 0.10, Math.sqrt(1 - 0.49 ** 2 - 0.47 ** 2 - 0.10 ** 2)]));
    const resolvedMargin = new MultiGroupMatcher(marginEntries).matchFaces([faceA, faceB], {
      threshold: 0.40,
      highThreshold: 0.48,
      minMargin: 0.05,
    });
    expect(resolvedMargin[0]).toMatchObject({ member: 'A', confidence: 'high' });
    expect(resolvedMargin[1]).toMatchObject({ member: 'B' });

    // High-score small-margin in allowDuplicates downgrades to 'medium' instead of 'high'
    const highSmallMargin = l2Normalize(
      new Float32Array([0.55, 0.52, 0, Math.sqrt(1 - 0.55 ** 2 - 0.52 ** 2)])
    );
    const dupGuard = new MultiGroupMatcher(marginEntries).matchFaces([highSmallMargin], {
      threshold: 0.42,
      highThreshold: 0.50,
      allowDuplicates: true,
      minMargin: 0.05,
    });
    expect(dupGuard[0]).toMatchObject({ member: 'A', confidence: 'medium' });

    // Borderline ambiguous face (margin < minMargin and score < highThreshold) is rejected
    const z = Math.sqrt(1 - 0.45 * 0.45 - 0.43 * 0.43);
    const ambiguousEmb = new Float32Array([0.45, 0.43, 0, z]);
    const guardRes = new MultiGroupMatcher(marginEntries).matchFaces([ambiguousEmb], {
      threshold: 0.42,
      highThreshold: 0.50,
      minMargin: 0.05,
    });
    expect(guardRes[0].member).toBeNull();
    expect(guardRes[0].confidence).toBe('unknown');

    // Sanity check buildMemberCanonicalId helper directly
    expect(
      buildMemberCanonicalId('nct_dream', { stageName: 'MARK', koreanName: '마크', birthYear: 1999 })
    ).toBe(
      buildMemberCanonicalId('nct_127', { stageName: 'MARK', koreanName: '마크', birthYear: 1999 })
    );
  });

  it('rgbaToNchwFloat32 converts RGBA to NCHW RGB with exact SCRFD and ArcFace normalization', () => {
    // 2x1 image: pixel0 = (255, 127, 0, 255), pixel1 = (0, 128, 255, 128)
    const rgba = new Uint8ClampedArray([255, 127, 0, 255, 0, 128, 255, 128]);

    // SCRFD: (px - 127.5) / 128.0
    const scrfd = rgbaToNchwFloat32(rgba, 2, 1, 127.5, 128.0);
    expect(scrfd.length).toBe(6);
    // R plane: [pixel0.R, pixel1.R]
    expect(scrfd[0]).toBeCloseTo((255 - 127.5) / 128.0, 5);
    expect(scrfd[1]).toBeCloseTo((0 - 127.5) / 128.0, 5);
    // G plane: [pixel0.G, pixel1.G]
    expect(scrfd[2]).toBeCloseTo((127 - 127.5) / 128.0, 5);
    expect(scrfd[3]).toBeCloseTo((128 - 127.5) / 128.0, 5);
    // B plane: [pixel0.B, pixel1.B]
    expect(scrfd[4]).toBeCloseTo((0 - 127.5) / 128.0, 5);
    expect(scrfd[5]).toBeCloseTo((255 - 127.5) / 128.0, 5);

    // ArcFace: (px - 127.5) / 127.5
    const arc = rgbaToNchwFloat32(rgba, 2, 1, 127.5, 127.5);
    expect(arc[0]).toBeCloseTo(1.0, 5);
    expect(arc[1]).toBeCloseTo(-1.0, 5);
    expect(arc[5]).toBeCloseTo(1.0, 5);
  });

  it('SCRFD decoder accurately recovers bbox & 5 keypoints across strides 8, 16, 32, applies NMS, clamps bboxes, and validates tensors', () => {
    const t = makeZeroScrfdOutputs();

    // Stride 8: grid (x=10, y=5), anchor=0 => center=(80, 40)
    const idx8 = (5 * 80 + 10) * 2;
    t.s8[idx8] = 0.88;
    t.b8[idx8 * 4 + 0] = 3.0; // x1 = 80 - 24 = 56
    t.b8[idx8 * 4 + 1] = 3.0; // y1 = 40 - 24 = 16
    t.b8[idx8 * 4 + 2] = 3.0; // x2 = 80 + 24 = 104
    t.b8[idx8 * 4 + 3] = 3.0; // y2 = 40 + 24 = 64
    t.k8[idx8 * 10 + 0] = -1.0; // kp0.x = 72
    t.k8[idx8 * 10 + 1] = -1.0; // kp0.y = 32

    // Stride 16: grid (x=15, y=10), anchor=1 => center=(240, 160)
    const idx16 = (10 * 40 + 15) * 2 + 1;
    t.s16[idx16] = 0.90;
    t.b16[idx16 * 4 + 0] = 2.0; // x1 = 240 - 32 = 208
    t.b16[idx16 * 4 + 1] = 2.0; // y1 = 160 - 32 = 128
    t.b16[idx16 * 4 + 2] = 2.0; // x2 = 240 + 32 = 272
    t.b16[idx16 * 4 + 3] = 2.0; // y2 = 160 + 32 = 192
    t.k16[idx16 * 10 + 0] = -0.5; // kp0.x = 232
    t.k16[idx16 * 10 + 1] = -0.5; // kp0.y = 152

    // Stride 32: grid (x=10, y=5), anchor=0 => center=(320, 160)
    const idx32 = (5 * 20 + 10) * 2;
    t.s32[idx32] = 0.92;
    t.b32[idx32 * 4 + 0] = 2.0; // x1 = 320 - 64 = 256
    t.b32[idx32 * 4 + 1] = 2.5; // y1 = 160 - 80 = 80
    t.b32[idx32 * 4 + 2] = 2.0; // x2 = 320 + 64 = 384
    t.b32[idx32 * 4 + 3] = 2.5; // y2 = 160 + 80 = 240
    t.k32[idx32 * 10 + 0] = -0.5; // kp0.x = 304
    t.k32[idx32 * 10 + 1] = -0.5; // kp0.y = 144

    // Overlapping lower-score duplicate at stride 32 anchor=1 (should be suppressed by NMS)
    const idx32Dup = idx32 + 1;
    t.s32[idx32Dup] = 0.70;
    t.b32[idx32Dup * 4 + 0] = 2.0;
    t.b32[idx32Dup * 4 + 1] = 2.5;
    t.b32[idx32Dup * 4 + 2] = 2.0;
    t.b32[idx32Dup * 4 + 3] = 2.5;

    const faces = decodeScrfdOutputs(
      [t.s8, t.s16, t.s32, t.b8, t.b16, t.b32, t.k8, t.k16, t.k32],
      640,
      640,
      0.5,
      0.5,
      0.4,
      20
    );
    expect(faces.length).toBe(3);
    // Highest score first (stride 32)
    expect(faces[0].bbox).toEqual([512, 160, 768, 480]);
    expect(faces[0].kps[0]).toEqual([608, 288]);
    // Stride 16
    expect(faces[1].bbox).toEqual([416, 256, 544, 384]);
    expect(faces[1].kps[0]).toEqual([464, 304]);
    // Stride 8
    expect(faces[2].bbox).toEqual([112, 32, 208, 128]);
    expect(faces[2].kps[0]).toEqual([144, 64]);

    // Clamping before minFaceSize rejects mostly off-screen faces
    const tEdge = makeZeroScrfdOutputs();
    const edgeIdx = (0 * 20 + 0) * 2; // center = (0, 0)
    tEdge.s32[edgeIdx] = 0.95;
    tEdge.b32[edgeIdx * 4 + 0] = 3.0; // x1 = -96
    tEdge.b32[edgeIdx * 4 + 1] = 3.0; // y1 = -96
    tEdge.b32[edgeIdx * 4 + 2] = 0.25; // x2 = +8 (visible width = 8 < minFaceSize 20)
    tEdge.b32[edgeIdx * 4 + 3] = 3.0; // y2 = +96
    const edgeFaces = decodeScrfdOutputs(
      [
        tEdge.s8,
        tEdge.s16,
        tEdge.s32,
        tEdge.b8,
        tEdge.b16,
        tEdge.b32,
        tEdge.k8,
        tEdge.k16,
        tEdge.k32,
      ],
      640,
      640,
      1.0,
      0.5,
      0.4,
      20,
      640,
      360
    );
    expect(edgeFaces.length).toBe(0);

    // Direct NMS test
    const dummyKps: Point2D[] = Array.from({ length: 5 }, () => [0, 0]);
    const nmsInput: DetectedFace[] = [
      { bbox: [10, 10, 50, 50], score: 0.7, kps: dummyKps },
      { bbox: [12, 12, 52, 52], score: 0.95, kps: dummyKps },
      { bbox: [200, 200, 250, 250], score: 0.8, kps: dummyKps },
    ];
    const kept = nms(nmsInput, 0.4);
    expect(kept.map((f) => f.score)).toEqual([0.95, 0.8]);

    // Malformed output count throws
    expect(() => decodeScrfdOutputs([t.s8, t.s16], 640, 640, 1.0)).toThrow(/Expected 9/i);
  });

  it('computePillPlacements staggers crowded 5-person, 7-person, 2-row Watch, pillarboxed, and short-viewport layouts with zero overlap', () => {
    const shortsBounds = { left: 0, top: 0, right: 380, bottom: 676 };

    const checkLayout = (
      items: PillLayoutInput[],
      placements: ReturnType<typeof computePillPlacements>,
      bounds: { left: number; top: number; right: number; bottom: number },
      isShorts: boolean,
      assertFaceClearance = true
    ) => {
      const safeTop = bounds.top + (isShorts ? 98 : 44);
      const safeBottom = bounds.bottom - (isShorts ? 128 : 44);
      for (let i = 0; i < placements.length; i++) {
        const r = placements[i].finalPillRect;
        expect(r.left).toBeGreaterThanOrEqual(bounds.left + 6);
        expect(r.right).toBeLessThanOrEqual(bounds.right - 6);
        if (safeTop <= safeBottom) {
          expect(r.top).toBeGreaterThanOrEqual(safeTop);
          expect(r.bottom).toBeLessThanOrEqual(safeBottom);
        }
        if (placements[i].stemX !== null) {
          expect(placements[i].stemX!).toBeGreaterThanOrEqual(0);
          expect(placements[i].stemX!).toBeLessThanOrEqual(items[i].w);
        }
        for (let j = i + 1; j < placements.length; j++) {
          const rj = placements[j].finalPillRect;
          const ox = Math.max(0, Math.min(r.right, rj.right) - Math.max(r.left, rj.left));
          const oy = Math.max(0, Math.min(r.bottom, rj.bottom) - Math.max(r.top, rj.top));
          expect(ox * oy, `Pill ${i} and Pill ${j} should not overlap`).toBe(0);
        }
        if (assertFaceClearance) {
          for (let f = 0; f < items.length; f++) {
            if (f === i) continue;
            const fi = items[f];
            const ox = Math.max(0, Math.min(r.right, fi.x1 + fi.w) - Math.max(r.left, fi.x1));
            const oy = Math.max(0, Math.min(r.bottom, fi.y1 + fi.h) - Math.max(r.top, fi.y1));
            expect(ox * oy, `Pill ${i} should not cover face ${f}`).toBe(0);
          }
        }
      }
    };

    // 0. computeInitialPillLeft parity
    expect(computeInitialPillLeft(2, 40, 100, 'left', shortsBounds)).toBe(8);
    expect(computeInitialPillLeft(338, 40, 100, 'right', shortsBounds)).toBe(272);
    expect(computeInitialPillLeft(170, 40, 100, 'center', shortsBounds)).toBe(140);

    // 1. 5-person row (mirrors real 3-group Shorts screenshot)
    const fiveFaces: PillLayoutInput[] = [
      { x1: 44, y1: 280, w: 46, h: 52, pillW: 112, pillH: 22, initialFlipped: false, initialPillLeft: 44 },
      { x1: 102, y1: 290, w: 46, h: 52, pillW: 102, pillH: 22, initialFlipped: false, initialPillLeft: 74 },
      { x1: 168, y1: 296, w: 46, h: 52, pillW: 106, pillH: 22, initialFlipped: false, initialPillLeft: 138 },
      { x1: 236, y1: 294, w: 46, h: 52, pillW: 96, pillH: 22, initialFlipped: false, initialPillLeft: 211 },
      { x1: 304, y1: 274, w: 46, h: 52, pillW: 104, pillH: 22, initialFlipped: false, initialPillLeft: 290 },
    ];
    const p5 = computePillPlacements(fiveFaces, shortsBounds, true);
    checkLayout(fiveFaces, p5, shortsBounds, true);
    expect(p5.some((p) => p.flipped)).toBe(true);

    // 2. 7-person ultra-dense row triggers tiered lifting while still achieving zero overlap
    const sevenFaces: PillLayoutInput[] = Array.from({ length: 7 }, (_, idx) => {
      const x1 = 18 + idx * 48;
      return {
        x1,
        y1: 290,
        w: 38,
        h: 44,
        pillW: 104,
        pillH: 22,
        initialFlipped: false,
        initialPillLeft: x1 + 19 - 52,
      };
    });
    const p7 = computePillPlacements(sevenFaces, shortsBounds, true);
    checkLayout(sevenFaces, p7, shortsBounds, true);
    expect(p7.some((p) => p.lift > 0)).toBe(true);

    // 3. 2-row Watch stage (pillarboxed bounds) keeps top-row pills clear of bottom-row faces
    const watchBounds = { left: 80, top: 20, right: 920, bottom: 500 };
    const twoRowFaces: PillLayoutInput[] = [
      { x1: 220, y1: 150, w: 50, h: 58, pillW: 92, pillH: 24, initialFlipped: false, initialPillLeft: 199 },
      { x1: 280, y1: 150, w: 50, h: 58, pillW: 92, pillH: 24, initialFlipped: false, initialPillLeft: 259 },
      { x1: 250, y1: 228, w: 50, h: 58, pillW: 92, pillH: 24, initialFlipped: false, initialPillLeft: 229 },
    ];
    const pWatch = computePillPlacements(twoRowFaces, watchBounds, false);
    checkLayout(twoRowFaces, pWatch, watchBounds, false);

    // 4. Very short viewport (< 226px) degrades safely with finite outputs
    const tinyBounds = { left: 0, top: 0, right: 320, bottom: 180 };
    const pTiny = computePillPlacements(
      [{ x1: -10, y1: 70, w: 40, h: 40, pillW: 96, pillH: 22, initialFlipped: false, initialPillLeft: -38 }],
      tinyBounds,
      true
    );
    expect(Number.isFinite(pTiny[0].dx)).toBe(true);
    expect(pTiny[0].finalPillRect.left).toBeGreaterThanOrEqual(6);
  });
});
