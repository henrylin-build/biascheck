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
  '케이팝',
  '아이돌',
  'dance practice',
  'dance challenge',
  'choreography',
  'performance',
  'comeback',
  '컴백',
  'stage',
  'teaser',
  'relay dance',
  'killing voice',
  "it's live",
  '챌린지',
  '댄스챌린지',
  '댄스',
  '안무',
  '커버댄스',
  '비하인드',
  '엔딩요정',
  '앵콜',
  '팬싸',
  '음방',
];

// Common English/Korean/Japanese words that collide with everyday non-K-Pop titles unless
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
  'ive',
  'kickflip',
  'new jeans',
  'seventeen',
  'svt',
  'say my name',
  'fifty fifty',
  'xg',
  'unis',
  'h2h',
  'bnd',
  'キキ',
  '아이들',
  '있지',
  '레벨',
  '키키',
  '엑소',
]);

const AMBIGUOUS_KOREAN_KEYWORDS = new Set(['아이들', '있지', '레벨', '키키', '엑소']);

const asciiKeywordRegexCache = new Map<string, RegExp>();
const hangulKeywordRegexCache = new Map<string, RegExp>();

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
    let re = asciiKeywordRegexCache.get(needle);
    if (!re) {
      re = new RegExp(`(^|[^a-z0-9])${escapeRegex(needle)}([^a-z0-9]|$)`, 'i');
      asciiKeywordRegexCache.set(needle, re);
    }
    return re.test(haystack);
  }

  if (requireHangulBoundary) {
    let re = hangulKeywordRegexCache.get(needle);
    if (!re) {
      re = new RegExp(`(^|[^가-힣a-z0-9])${escapeRegex(needle)}([^가-힣a-z0-9]|$)`, 'i');
      hangulKeywordRegexCache.set(needle, re);
    }
    return re.test(haystack);
  }

  return haystack.includes(needle);
}

function isBtsBehindTheScenesFraming(rawText: string): boolean {
  if (/\bbehind\s+the\s+scenes?\b/i.test(rawText)) return true;
  if (/[([]\s*bts\s*[)\]]/i.test(rawText)) return true;
  return false;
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
 * Extract compact `#hashtag` and `@handle` tokens (lowercased, stripped of
 * leading `#`/`@` and separator punctuation) for matching spaceless Shorts tags
 * such as `#alldayproject` or `@LE_SSERAFIM_official`.
 */
function extractCompactTags(rawText: string): Set<string> {
  const tags = new Set<string>();
  const matches = rawText.match(/[#@][\p{L}\p{N}._-]+/gu);
  if (!matches) return tags;

  for (const token of matches) {
    const body = token.slice(1).toLowerCase();
    const compact = body.replace(/[._-]+/g, '');
    if (compact) tags.add(compact);
    const trimmedOfficial = compact
      .replace(/^official/, '')
      .replace(/official$/, '');
    if (trimmedOfficial.length >= 5) {
      tags.add(trimmedOfficial);
    }
  }
  return tags;
}

function extractHandles(rawText: string): string[] {
  const matches = rawText.match(/@[\p{L}\p{N}._-]+/gu);
  return matches ?? [];
}

function matchesCompactTag(compactTags: Set<string>, keyword: string): boolean {
  if (compactTags.size === 0) return false;
  const compactKw = keyword.trim().toLowerCase().replace(/[\s._-]+/g, '');
  if (compactKw.length < 5) return false;
  return compactTags.has(compactKw);
}

const OFFICIAL_CHANNEL_TAGS = [
  'official',
  'topic',
  'bighit',
  'pledis',
  'smtown',
  'jyp',
  'yg',
  'hybe',
  'starship',
  'cube',
  'wakeone',
  'belift',
  'band official',
];

/**
 * Check if a YouTube channel name / Shorts `@handle` directly identifies the
 * group's own official channel (e.g. `TWICE`, `@TWICE`, `@TXT_bighit`,
 * `@STAYC_official`, `@weareoneEXO`). Used to corroborate ambiguous keywords
 * on emoji-only or minimal-title Shorts.
 */
function hasOfficialChannelMatch(channelName: string, keyword: string): boolean {
  const raw = channelName.trim().toLowerCase();
  const needle = keyword.trim().toLowerCase();
  if (!raw || !needle) return false;

  const cleaned = raw
    .replace(/^@+/, '')
    .replace(/[_.-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  const compactChannel = cleaned.replace(/\s+/g, '');
  const compactNeedle = needle.replace(/[\s._-]+/g, '');

  if (cleaned === needle || compactChannel === compactNeedle) return true;
  if (compactChannel === `weareone${compactNeedle}`) return true;

  for (const suffix of OFFICIAL_CHANNEL_TAGS) {
    if (
      cleaned === `${needle} ${suffix}` ||
      cleaned === `${suffix} ${needle}` ||
      compactChannel === `${compactNeedle}${suffix.replace(/\s+/g, '')}` ||
      compactChannel === `${suffix.replace(/\s+/g, '')}${compactNeedle}`
    ) {
      return true;
    }
  }
  return false;
}

interface ScoredGroup {
  group: GroupConfig;
  score: number;
  strongMultiGroup: boolean;
  hasOfficialChannelHit: boolean;
}

function scoreGroupsFromTitle(
  title: string,
  registry: GroupsRegistry,
  channelName = '',
  extraContext = ''
): ScoredGroup[] {
  const rawCombined = `${title} ${channelName} ${extraContext}`;
  const haystack = rawCombined.toLowerCase();
  if (!haystack.trim()) return [];

  const spacedHaystack = haystack.includes('_') ? haystack.replace(/_/g, ' ') : haystack;
  const compactTags = extractCompactTags(rawCombined);
  const extraHandles = extractHandles(extraContext);
  const btsBehindTheScenes = isBtsBehindTheScenesFraming(rawCombined);

  const matchesText = (keyword: string, requireHangulBoundary = false): boolean =>
    containsKeyword(haystack, keyword, requireHangulBoundary) ||
    (spacedHaystack !== haystack &&
      containsKeyword(spacedHaystack, keyword, requireHangulBoundary));

  const hasKpopContext = KPOP_CONTEXT_TERMS.some((t) => matchesText(t));
  const scored: ScoredGroup[] = [];

  for (const group of registry.groups) {
    let score = 0;

    // 1. Song keywords: prefer longer / multi-word matches; require K-Pop context
    //    for standalone detection (single song without context only gives +100 < 200).
    let bestSongScore = 0;
    let matchedSongCount = 0;
    for (const song of group.songKeywords ?? []) {
      const needle = song.trim().toLowerCase();
      if (!needle || !matchesText(needle)) continue;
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
      const stageHit = m.stageName.length >= 2 && matchesText(m.stageName);
      const krHit = m.koreanName.length >= 2 && matchesText(m.koreanName);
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
    let hasAmbiguousNonKoreanHit = false;
    let hasNonBtsAmbiguousHit = false;
    let hasBtsOnlyHit = false;
    let hasArtistTagHit = false;
    let hasPrimaryOfficialChannelHit = false;
    let hasExtraOfficialHandleHit = false;

    for (const kw of group.keywords) {
      const needle = kw.trim().toLowerCase();
      if (!needle) continue;
      const isAmbiguous = AMBIGUOUS_GROUP_KEYWORDS.has(needle);
      const requireHangulBoundary = AMBIGUOUS_KOREAN_KEYWORDS.has(needle);
      const isPrimaryOfficialChannel = hasOfficialChannelMatch(channelName, needle);
      const isExtraOfficialHandle =
        !isPrimaryOfficialChannel && extraHandles.some((h) => hasOfficialChannelMatch(h, needle));
      const isOfficialChannel = isPrimaryOfficialChannel || isExtraOfficialHandle;
      const matched =
        matchesText(needle, requireHangulBoundary) ||
        matchesCompactTag(compactTags, needle) ||
        isOfficialChannel;
      if (!matched) continue;

      if (isPrimaryOfficialChannel) hasPrimaryOfficialChannelHit = true;
      if (isExtraOfficialHandle) hasExtraOfficialHandleHit = true;

      if (!isAmbiguous) {
        hasUnambiguousGroupHit = true;
      } else {
        hasAmbiguousGroupHit = true;
        if (needle === 'bts') {
          hasBtsOnlyHit = true;
        } else {
          hasNonBtsAmbiguousHit = true;
        }
        if (!requireHangulBoundary) {
          hasAmbiguousNonKoreanHit = true;
        }
        if (hasArtistQuotedTitleTag(title, needle)) {
          hasArtistTagHit = true;
        }
      }
    }

    const hasOfficialChannelHit = hasPrimaryOfficialChannelHit || hasExtraOfficialHandleHit;

    // Exclude "Behind The Scenes" / "(BTS)" framing from matching `bts` via generic K-Pop
    // context alone — require explicit BTS corroboration (song, member, channel, artist tag, or #bts).
    const btsBlockedByBehindTheScenes =
      hasBtsOnlyHit &&
      !hasNonBtsAmbiguousHit &&
      btsBehindTheScenes &&
      !(
        hasArtistTagHit ||
        hasOfficialChannelHit ||
        matchedSongCount > 0 ||
        totalMemberHits > 0 ||
        compactTags.has('bts')
      );

    const corroboratedAmbiguous =
      hasAmbiguousGroupHit &&
      !btsBlockedByBehindTheScenes &&
      (hasKpopContext ||
        hasArtistTagHit ||
        hasOfficialChannelHit ||
        matchedSongCount > 0 ||
        totalMemberHits > 0);

    if (hasUnambiguousGroupHit || hasOfficialChannelHit) {
      score += 500;
      if (hasPrimaryOfficialChannelHit) {
        score += 50;
      } else if (hasExtraOfficialHandleHit) {
        score += 25;
      }
    } else if (corroboratedAmbiguous) {
      // Score +400 (below unambiguous +500 so e.g. "에스파 넥스트 레벨 직캠" picks aespa)
      score += 400;
    }

    const strongMultiGroup =
      hasUnambiguousGroupHit ||
      hasOfficialChannelHit ||
      krMemberHits >= 2 ||
      (totalMemberHits >= 2 && hasKpopContext) ||
      (corroboratedAmbiguous &&
        (hasAmbiguousNonKoreanHit ||
          hasArtistTagHit ||
          matchedSongCount > 0 ||
          totalMemberHits > 0));

    if (score >= 200) {
      scored.push({ group, score, strongMultiGroup, hasOfficialChannelHit });
    }
  }

  return scored.sort(
    (a, b) =>
      b.score - a.score || Number(b.hasOfficialChannelHit) - Number(a.hasOfficialChannelHit)
  );
}

/**
 * Auto-detect one or more K-Pop groups from a YouTube title / channel / Shorts
 * metadata (hashtags & audio attribution). Supports cross-group dance challenge
 * ("cha") videos mentioning 2–4 groups without falling into single-winner ties,
 * while still rejecting ambiguous song-only ties.
 */
export function detectGroupsFromTitle(
  title: string,
  registry: GroupsRegistry,
  channelName = '',
  extraContext = '',
  maxGroups = 4
): GroupConfig[] {
  const scored = scoreGroupsFromTitle(title, registry, channelName, extraContext);
  if (scored.length === 0) return [];

  const limit = Math.max(1, maxGroups);
  const strongMatches = scored.filter((s) => s.strongMultiGroup);

  if (strongMatches.length >= 1) {
    // Never let a lower-scoring strongMatch discard a higher-scoring top scorer.
    if (scored[0].score > strongMatches[0].score) {
      const topScore = scored[0].score;
      const topTiedNonStrong = scored.filter((s) => s.score === topScore && !s.strongMultiGroup);
      const combined: ScoredGroup[] = [];
      if (topTiedNonStrong.length === 1) {
        combined.push(scored[0]);
      }
      for (const s of strongMatches) {
        if (s !== scored[0] && s.score >= topScore - 150) {
          combined.push(s);
        }
      }
      if (combined.length > 0) {
        return combined.slice(0, limit).map((s) => s.group);
      }
    }

    if (strongMatches.length >= 2) {
      return strongMatches.slice(0, limit).map((s) => s.group);
    }
    return [strongMatches[0].group];
  }

  // Fallback for song-only / weak matches: require a unique winner (reject ties)
  if (scored.length > 1 && scored[0].score === scored[1].score) {
    return [];
  }
  return [scored[0].group];
}

/**
 * Auto-detect a single K-Pop group from YouTube video title / channel name /
 * Shorts metadata using word-boundary-safe group names (EN/KR/JP), context-gated
 * ambiguous names, specificity-weighted song titles, and exact tie rejection.
 */
export function detectGroupFromTitle(
  title: string,
  registry: GroupsRegistry,
  channelName = '',
  extraContext = ''
): GroupConfig | null {
  const scored = scoreGroupsFromTitle(title, registry, channelName, extraContext);
  if (scored.length === 0) return null;
  if (scored.length > 1 && scored[0].score === scored[1].score) {
    return null;
  }
  return scored[0].group;
}
