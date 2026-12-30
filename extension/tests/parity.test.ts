import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { detectGroupFromTitle } from '../src/shared/groups';
import { ClosedSetMatcher } from '../src/shared/matcher';
import { decodeScrfdOutputs } from '../src/shared/scrfd';
import type { GalleryJson, GroupsRegistry } from '../src/shared/types';
import { ARCFACE_DST_112, umeyamaSimilarityMatrix } from '../src/shared/umeyama';

const ROOT = resolve(__dirname, '../..');
const FIXTURE_PATH = resolve(ROOT, 'phase0/outputs/ts_parity_fixtures.json');
const GALLERY_R50_PATH = resolve(ROOT, 'extension/public/galleries/illit_r50.json');
const GALLERY_MBF_PATH = resolve(ROOT, 'extension/public/galleries/illit_mbf.json');
const GROUPS_PATH = resolve(ROOT, 'extension/public/galleries/groups.json');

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

  it('YouTube title auto-detector handles multi-group EN/KR/JP, song context, and word-boundary safety', () => {
    const registry: GroupsRegistry = JSON.parse(readFileSync(GROUPS_PATH, 'utf-8'));
    expect(detectGroupFromTitle("[MPD직캠] 아일릿 원희 직캠 4K 'Magnetic'", registry)?.id).toBe('illit');
    expect(detectGroupFromTitle("ILLIT 'Cherish (My Love)' Official MV", registry)?.id).toBe('illit');
    expect(detectGroupFromTitle("アイリット Magnetic パフォーマンス", registry)?.id).toBe('illit');
    expect(detectGroupFromTitle("Lucky Girl Syndrome 4K Stage", registry)?.id).toBe('illit');
    expect(detectGroupFromTitle("Random Cooking Tutorial 4K", registry)).toBeNull();
    // Crucial word-boundary check: "ive" inside "Live" / "Five" / "Give" must NOT false-match IVE!
    expect(detectGroupFromTitle("Live Five Minute Drive & Give Away", registry)).toBeNull();
    if (registry.groups.some((g) => g.id === 'ive')) {
      expect(detectGroupFromTitle("[얼빡직캠 4K] 아이브 장원영 '해야 (HEYA)'", registry)?.id).toBe('ive');
      expect(detectGroupFromTitle("IVE 'REBEL HEART' Official MV", registry)?.id).toBe('ive');
    }
    if (registry.groups.some((g) => g.id === 'tuide')) {
      expect(detectGroupFromTitle("[페이스캠4K] 튜이드 서희 'SUN KISS' (TUIDE SEOHEE)", registry)?.id).toBe('tuide');
      expect(detectGroupFromTitle("TUIDE 'SUN KISS' Studio Choom 4K", registry)?.id).toBe('tuide');
    }
  });

  it('SCRFD decoder accurately recovers bbox & 5 keypoints from stride anchors', () => {
    // 640x640 -> stride 8 (12800), 16 (3200), 32 (800)
    const s8 = new Float32Array(12800);
    const s16 = new Float32Array(3200);
    const s32 = new Float32Array(800);
    const b8 = new Float32Array(12800 * 4);
    const b16 = new Float32Array(3200 * 4);
    const b32 = new Float32Array(800 * 4);
    const k8 = new Float32Array(12800 * 10);
    const k16 = new Float32Array(3200 * 10);
    const k32 = new Float32Array(800 * 10);

    // Place a single face at stride=32, grid (x=10, y=5), anchor=0 => center=(320, 160)
    const idx = (5 * 20 + 10) * 2;
    s32[idx] = 0.92;
    b32[idx * 4 + 0] = 2.0; // x1 = 320 - 64 = 256
    b32[idx * 4 + 1] = 2.5; // y1 = 160 - 80 = 80
    b32[idx * 4 + 2] = 2.0; // x2 = 320 + 64 = 384
    b32[idx * 4 + 3] = 2.5; // y2 = 160 + 80 = 240
    k32[idx * 10 + 0] = -0.5; // kp0.x = 320 - 16 = 304
    k32[idx * 10 + 1] = -0.5; // kp0.y = 160 - 16 = 144

    const faces = decodeScrfdOutputs([s8, s16, s32, b8, b16, b32, k8, k16, k32], 640, 640, 0.5, 0.5);
    expect(faces.length).toBe(1);
    expect(faces[0].bbox).toEqual([512, 160, 768, 480]);
    expect(faces[0].kps[0]).toEqual([608, 288]);
  });
});
