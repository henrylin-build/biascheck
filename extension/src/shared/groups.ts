import type { GroupConfig, GroupsRegistry } from './types';

const KPOP_CONTEXT_TERMS = [
  'official mv',
  'official m/v',
  'official music video',
  'mv',
  'm/v',
  'fancam',
  'facecam',
  'fullcam',
  '직캠',
  '풀캠',
  '페이스캠',
  '무대',
  'm2',
  'studio choom',
  'inkigayo',
  'music bank',
  'mcountdown',
  'music core',
  'show champion',
  'kbs',
  'sbs',
  'mbc',
  'mnet',
  'kpop',
  'k-pop',
  'dance practice',
  'choreography',
  'performance',
  'comeback',
  'stage',
  'teaser',
  'relay dance',
  'killing voice',
  "it's live",
];

// Common English/Korean words that collide with everyday non-K-Pop titles unless
// corroborated by K-Pop context, a matching group song/member, or artist title framing.
const AMBIGUOUS_GROUP_KEYWORDS = new Set([
  'twice',
  'bts',
  'txt',
  'tws',
  'treasure',
  'red velvet',
  'qwer',
  'kepler',
  'stayc',
  'exo',
  '아이들',
  '있지',
  '레벨',
  '키키',
  '엑소',
]);

const AMBIGUOUS_KOREAN_KEYWORDS = new Set(['아이들', '있지', '레벨', '키키', '엑소']);

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function isAsciiString(value: string): boolean {
  return /^[\x00-\x7F]+$/.test(value);
}

function containsKeyword(haystack: string, keyword: string, requireHangulBoundary = false): boolean {
  const needle = keyword.trim().toLowerCase();
  if (!needle) return false;

  // Apply ASCII word-boundary matching to ALL ASCII tokens (regardless of length)
  // so substrings like "baddie" in "2 baddies", "magnetic" in "electromagnetic",
  // "ive" in "live", or "rising" in "surprising" never false-match.
  if (isAsciiString(needle)) {
    const escaped = escapeRegex(needle);
    return new RegExp(`(^|[^a-z0-9])${escaped}([^a-z0-9]|$)`, 'i').test(haystack);
  }

  if (requireHangulBoundary) {
    const escaped = escapeRegex(needle);
    return new RegExp(`(^|[^가-힣a-z0-9])${escaped}([^가-힣a-z0-9]|$)`, 'i').test(haystack);
  }

  return haystack.includes(needle);
}

/**
 * Check if an ambiguous ASCII group keyword appears as a standalone artist tag
 * introducing a quoted track title, e.g. `TWICE "Strategy"` or `BTS 'Dynamite'`.
 */
function hasArtistQuotedTitleTag(rawTitle: string, keyword: string): boolean {
  const needle = keyword.trim().toLowerCase();
  if (!needle || !isAsciiString(needle)) return false;
  const escaped = escapeRegex(needle);
  return new RegExp(
    `(?:^|[\\s\\[\\(•|/-])${escaped}\\s+['"\u2018\u201C\u300C\u300E]`,
    'i'
  ).test(rawTitle);
}

/**
 * Auto-detect K-Pop group from YouTube video title / channel name using
 * word-boundary-safe group names (EN/KR/JP), context-gated ambiguous names,
 * specificity-weighted song titles, and exact tie rejection.
 */
export function detectGroupFromTitle(
  title: string,
  registry: GroupsRegistry,
  channelName = ''
): GroupConfig | null {
  const haystack = `${title} ${channelName}`.toLowerCase();
  if (!haystack.trim()) return null;

  const hasKpopContext = KPOP_CONTEXT_TERMS.some((t) => containsKeyword(haystack, t));

  let bestGroup: GroupConfig | null = null;
  let bestScore = 0;
  let isTie = false;

  for (const group of registry.groups) {
    let score = 0;

    // 1. Song keywords: prefer longer / multi-word matches; require K-Pop context
    //    for standalone detection (single song without context only gives +100 < 200).
    let bestSongScore = 0;
    let matchedSongCount = 0;
    for (const song of group.songKeywords ?? []) {
      const needle = song.trim().toLowerCase();
      if (!needle || !containsKeyword(haystack, needle)) continue;
      matchedSongCount++;

      let songScore = 0;
      const isAscii = isAsciiString(needle);
      const isMultiWord = /\s/.test(needle);

      if (hasKpopContext) {
        if (isAscii && needle.length <= 3) {
          // Very short ASCII acronyms (e.g. "gpt", "omg", "hot") cannot win alone
          songScore = 100;
        } else if (isMultiWord || !isAscii) {
          songScore = 250 + Math.min(100, needle.length);
        } else {
          songScore = 200 + Math.min(40, needle.length);
        }
      } else if (needle.length >= 7 || !isAscii) {
        // Without K-Pop context, a song alone stays below the 200 threshold
        // but can corroborate an ambiguous group keyword.
        songScore = 100;
      }

      if (songScore > bestSongScore) {
        bestSongScore = songScore;
      }
    }
    score += bestSongScore;
    if (hasKpopContext && matchedSongCount >= 2) {
      score += 50;
    }

    // 2. Member name hits: Korean member pairs work without K-Pop context;
    //    English member pairs REQUIRE K-Pop context so Western names don't false-match.
    let krMemberHits = 0;
    let totalMemberHits = 0;
    for (const m of group.members) {
      const stageHit = m.stageName.length >= 2 && containsKeyword(haystack, m.stageName);
      const krHit = m.koreanName.length >= 2 && containsKeyword(haystack, m.koreanName);
      if (krHit) krMemberHits++;
      if (stageHit || krHit) totalMemberHits++;
    }
    if (krMemberHits >= 2 || (totalMemberHits >= 2 && hasKpopContext)) {
      score += 400;
    } else if (totalMemberHits === 1 && hasKpopContext) {
      score += 100;
    }

    // 3. Group name keywords (capped at ONE hit per group — never double-count
    //    overlapping keywords like "여자아이들" + "아이들").
    let hasUnambiguousGroupHit = false;
    let hasAmbiguousGroupHit = false;
    let hasArtistTagHit = false;

    for (const kw of group.keywords) {
      const needle = kw.trim().toLowerCase();
      if (!needle) continue;
      const isAmbiguous = AMBIGUOUS_GROUP_KEYWORDS.has(needle);
      const requireHangulBoundary = AMBIGUOUS_KOREAN_KEYWORDS.has(needle);
      if (!containsKeyword(haystack, needle, requireHangulBoundary)) continue;

      if (!isAmbiguous) {
        hasUnambiguousGroupHit = true;
        break;
      } else {
        hasAmbiguousGroupHit = true;
        if (hasArtistQuotedTitleTag(title, needle)) {
          hasArtistTagHit = true;
        }
      }
    }

    if (hasUnambiguousGroupHit) {
      score += 500;
    } else if (
      hasAmbiguousGroupHit &&
      (hasKpopContext || hasArtistTagHit || matchedSongCount > 0 || totalMemberHits > 0)
    ) {
      // Score +400 (below unambiguous +500 so e.g. "에스파 넥스트 레벨 직캠" picks aespa)
      score += 400;
    }

    if (score > bestScore) {
      bestScore = score;
      bestGroup = group;
      isTie = false;
    } else if (score === bestScore && score > 0) {
      isTie = true;
    }
  }

  return bestScore >= 200 && !isTie ? bestGroup : null;
}
