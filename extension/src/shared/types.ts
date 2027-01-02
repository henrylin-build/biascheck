export type ModelTier = 'hd' | 'lite';
export type ExecutionProviderMode = 'auto' | 'webgpu' | 'wasm';
export type ConfidenceTier = 'high' | 'medium' | 'unknown';

export const ALL_GROUPS_ID = '__all__';
export const MULTI_GROUPS_ID = '__multi__';

export interface MemberMeta {
  stageName: string;
  koreanName: string;
  birthYear: number;
  nationality: string;
  color: string;
}

export interface GroupConfig {
  id: string;
  displayName: string;
  koreanName: string;
  keywords: string[];
  songKeywords?: string[];
  galleries: {
    hd: string;
    lite: string;
  };
  members: MemberMeta[];
}

export interface GroupsRegistry {
  version: number;
  groups: GroupConfig[];
}

export interface GalleryJson {
  groupId: string;
  dim: number;
  members: Record<string, number[]>;
}

export interface ExtensionSettings {
  selectedGroupId: string; // 'auto', ALL_GROUPS_ID ('__all__'), or specific group id e.g. 'illit'
  modelTier: ModelTier;
  providerMode: ExecutionProviderMode;
  allowDuplicates: boolean; // Useful for split-screen Reaction videos
  showUnknown: boolean; // Default false: hide backup dancers / unmatched faces
  threshold: number; // Default 0.30
  highThreshold: number; // Default 0.40
  biases: Record<string, string[]>; // groupId -> favorite member stageNames
}

export const DEFAULT_SETTINGS: ExtensionSettings = {
  selectedGroupId: 'auto',
  modelTier: 'hd',
  providerMode: 'auto',
  allowDuplicates: false,
  showUnknown: false,
  threshold: 0.30,
  highThreshold: 0.40,
  biases: {},
};

export interface CandidateScore {
  member: string;
  groupId?: string;
  score: number;
}

export interface IdentifiedFace {
  /** Normalized [0..1] bbox coordinates relative to video frame width/height */
  nx1: number;
  ny1: number;
  nx2: number;
  ny2: number;
  detScore: number;
  facePx: number;
  member: string | null;
  groupId?: string | null;
  score: number;
  confidence: ConfidenceTier;
  topCandidates: CandidateScore[];
}

export interface InferenceTelemetry {
  provider: 'webgpu' | 'wasm';
  modelTier: ModelTier;
  groupId: string;
  groupIds?: string[];
  crossGroupHits?: number;
  detMs: number;
  recMs: number;
  totalMs: number;
  loadMs: number;
  faceCount: number;
  captureMethod: 'video-canvas' | 'visible-tab';
  timestamp: number;
}

export interface IdentifyResponse {
  ok: boolean;
  error?: string;
  faces: IdentifiedFace[];
  telemetry?: InferenceTelemetry;
}

export interface ActivePageInfoResponse {
  ok: boolean;
  error?: string;
  isYouTubeWatch: boolean;
  isShorts?: boolean;
  title: string;
  detectedGroupId: string | null;
  detectedGroupName: string | null;
}

export interface CropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

// Chrome Runtime Messages
export type RuntimeMessage =
  | {
      type: 'IDENTIFY_FRAME';
      imageDataUrl: string;
      videoWidth: number;
      videoHeight: number;
      groupId: string;
      groupIds?: string[];
      crossGroupFallback?: boolean;
      captureMethod: 'video-canvas' | 'visible-tab';
      cropRect?: CropRect;
    }
  | {
      type: 'CAPTURE_TAB_AND_IDENTIFY';
      groupId: string;
      groupIds?: string[];
      crossGroupFallback?: boolean;
      cropRect: CropRect;
      videoWidth: number;
      videoHeight: number;
    }
  | {
      type: 'OFFSCREEN_IDENTIFY';
      imageDataUrl: string;
      videoWidth: number;
      videoHeight: number;
      groupId: string;
      groupIds?: string[];
      crossGroupFallback?: boolean;
      settings: ExtensionSettings;
      captureMethod: 'video-canvas' | 'visible-tab';
      cropRect?: CropRect;
    }
  | {
      type: 'OFFSCREEN_IDLE_UNLOAD';
    }
  | {
      type: 'TRIGGER_IDENTIFY_FROM_POPUP';
    }
  | {
      type: 'GET_ACTIVE_PAGE_INFO';
    };
