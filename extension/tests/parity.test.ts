import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { detectGroupFromTitle } from '../src/shared/groups';
import { linearSumAssignment } from '../src/shared/hungarian';
import { ClosedSetMatcher, cosineDot, l2Normalize } from '../src/shared/matcher';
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
});
