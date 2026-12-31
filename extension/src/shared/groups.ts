import type { GroupConfig, GroupsRegistry } from './types';

const KPOP_CONTEXT_TERMS = [
  'mv',
  'official',
  'fancam',
  'facecam',
  'fullcam',
  'stage',
  '직캠',
  '풀캠',
  '페이스캠',
  '무대',
  'm2',
  'studio choom',
  'inkigayo',
  'music bank',
  'mcountdown',
  'kbs',
  'sbs',
  'mbc',
  'kpop',
  'k-pop',
  'dance',
  'performance',
  'choreography',
];

function containsKeyword(haystack: string, keyword: string): boolean {
  const needle = keyword.trim().toLowerCase();
  if (!needle) return false;
  // Short ASCII tokens like "ive" or "tws" MUST use word boundaries so "live"/"give"/"five" don't false-match!
  const isAscii = /^[\x00-\x7F]+$/.test(needle);
  if (isAscii && needle.length <= 5) {
    const escaped = needle.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    return new RegExp(`(^|[^a-z0-9])${escaped}([^a-z0-9]|$)`, 'i').test(haystack);
  }
  return haystack.includes(needle);
}

/**
 * Auto-detect K-Pop group from YouTube video title / channel name using
 * word-boundary-safe group names (EN/KR/JP) + K-Pop context-weighted song titles.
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

  for (const group of registry.groups) {
    let score = 0;

    // Group name keywords (high weight)
    for (const kw of group.keywords) {
      if (containsKeyword(haystack, kw)) {
        score += 5;
      }
    }

    // Song keywords (medium weight, boosted in K-Pop context; ignored if ambiguous short word without K-Pop context)
    for (const song of group.songKeywords ?? []) {
      if (containsKeyword(haystack, song)) {
        if (song.length >= 7 || hasKpopContext) {
          score += hasKpopContext ? 2 : 1;
        }
      }
    }

    // Member Korean/stage name boost if 2+ members of the group appear in title
    let memberHits = 0;
    for (const m of group.members) {
      const stageHit = m.stageName.length >= 2 && containsKeyword(haystack, m.stageName);
      const krHit = m.koreanName.length >= 2 && containsKeyword(haystack, m.koreanName);
      if (stageHit || krHit) {
        memberHits++;
      }
    }
    if (memberHits >= 2) {
      score += 4;
    } else if (memberHits === 1 && hasKpopContext) {
      score += 1;
    }

    if (score > bestScore) {
      bestScore = score;
      bestGroup = group;
    }
  }

  return bestScore >= 2 ? bestGroup : null;
}
