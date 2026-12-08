export type ControlMode =
  | "disconnected"
  | "idle"
  | "hold"
  | "joint"
  | "cartesian"
  | "guide"
  | "settling"
  | "fault";

export interface JointTelemetry {
  name: string;
  q_rad: number;
  q_deg: number;
  dq_rad_s: number;
  tau_nm: number;
  q_cmd_deg: number;
  mode: number;
  temp_c: number;
  voltage_v: number;
  error_code: number;
}

export interface GripperState {
  enabled: boolean;
  detected: boolean;
  active: boolean;
  q_rad: number;
  logical_q_rad?: number;
  wrap_offset_rad?: number;
  opening: number;
  goal_opening: number;
  force_scale?: number;
  grasping?: boolean;
  torque_limited?: boolean;
  fault?: string | null;
  tau_nm: number;
  temp_c: number;
  mode: number;
  error_code: number;
}

export interface TcpState {
  xyz_m: [number, number, number];
  rpy_rad: [number, number, number];
  rpy_deg: [number, number, number];
  target_xyz_m: [number, number, number] | null;
  target_rpy_deg: [number, number, number] | null;
  links: Record<string, [number, number, number]>;
  link_poses?: Record<string, [number, number, number, number, number, number, number]>;
}

export interface ArmLimits {
  lower_rad: number[];
  upper_rad: number[];
  lower_deg: number[];
  upper_deg: number[];
}

export interface JointLimitWarning {
  joint: string;
  side: "min" | "max";
  margin_deg: number;
}

export interface SafetyState {
  min_singular_value: number;
  near_singularity: boolean;
  near_limits: JointLimitWarning[];
  workspace_clamped: boolean;
  floor_clamped: boolean;
  min_z_m: number;
}

export interface ArmState {
  name: string;
  side: "left" | "right";
  enabled: boolean;
  port: string;
  port_exists: boolean;
  mock: boolean;
  connected: boolean;
  mode: ControlMode;
  settling_progress?: number | null;
  motion_active?: boolean;
  fault: string | null;
  speed_scale: number;
  gravity_comp: boolean;
  gravity_scale: number;
  base_yaw_deg?: number;
  operator_yaw_deg: number;
  camera: string | null;
  safety?: SafetyState;
  limits: ArmLimits;
  joints: JointTelemetry[];
  tcp: TcpState | null;
  gripper: GripperState | null;
}

export interface CameraInfo {
  name: string;
  role?: "wrist" | "scene";
  device: string;
  label: string;
  exists: boolean;
  mock: boolean;
  active: boolean;
  error: string | null;
  depth_supported?: boolean;
  depth_device?: string | null;
  depth_exists?: boolean;
  depth_active?: boolean;
  depth_error?: string | null;
  min_depth_m?: number;
  max_depth_m?: number;
}

export interface HostGamepadState {
  supported: boolean;
  device: string;
  connected: boolean;
  id: string;
  bound_arm: string | null;
  require_deadman: boolean;
  lx: number;
  ly: number;
  rx: number;
  ry: number;
  lt: number;
  rt: number;
  lb: boolean;
  rb: boolean;
  active_buttons: number[];
  raw_axes: number[];
  output_twist: number[];
}

export interface SavedPose {
  name: string;
  kind: "last" | "custom";
  q_rad: number[];
  tcp_xyz_m: [number, number, number] | null;
  gripper_opening: number | null;
  updated_at: number;
}

export interface ArmPoseBook {
  last: SavedPose | null;
  saved: SavedPose[];
}

export interface RecordingState {
  recording: boolean;
  preparing?: boolean;
  saving?: boolean;
  arm: string | null;
  task: string;
  default_task?: string;
  record_video: boolean;
  record_wrist_video?: boolean;
  record_scene_video?: boolean;
  fps: number;
  frames: number;
  duration_s: number;
  error: string | null;
  event_seq?: number;
  last_event?: string;
  last_saved_episode?: EpisodeMeta | null;
}

export interface PlaybackState {
  active: boolean;
  phase: "idle" | "approaching" | "playing" | "paused";
  episode_index: number | null;
  arm: string | null;
  task: string;
  speed: number;
  loop: boolean;
  progress: number;
  current_s: number;
  duration_s: number;
  loop_count: number;
  error: string | null;
}

export interface EpisodeMeta {
  episode_index: number;
  arm: string;
  side: "left" | "right";
  task: string;
  length: number;
  fps: number;
  duration_s: number;
  source_mode: string;
  has_video: boolean;
  has_wrist_video?: boolean;
  has_scene_video?: boolean;
  data_file: string;
  video_file: string | null;
  wrist_video_file?: string | null;
  scene_video_file?: string | null;
  created_at: number;
}

export interface PolicyPreset {
  id: string;
  label: string;
  url: string;
}

export interface PolicyState {
  active: boolean;
  phase: "idle" | "homing" | "running" | "stopping";
  arm: string | null;
  model_label?: string;
  policy_url: string;
  prompt: string;
  presets?: PolicyPreset[];
  api_key_configured: boolean;
  exec_steps: number;
  speed_scale: number;
  max_duration_s: number;
  max_jump_rad: number;
  fps: number;
  reset_home: boolean;
  record_video: boolean;
  chunk: number;
  steps: number;
  elapsed_s: number;
  last_rtt_ms: number | null;
  last_srv_ms: number | null;
  last_dq0_rad: number | null;
  last_grip: number | null;
  ckpt_name: string | null;
  error: string | null;
  last_episode?: EpisodeMeta | null;
}

export interface VlmStepEvent {
  step: number;
  kind: "init" | "tool" | "warn" | "final";
  elapsed_s: number;
  summary?: string;
  llm_ms?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  reasoning?: string;
  content?: string;
  warning?: string | null;
  tools?: string[];
}

export interface VlmState {
  active: boolean;
  phase: "idle" | "running" | "stopping";
  arm: string | null;
  profile: string;
  protocol_version: string;
  base_url: string;
  model: string;
  api_key_configured: boolean;
  prompt: string;
  reasoning_effort: "low" | "high" | "xhigh" | "none";
  max_steps: number;
  max_images_in_context: number;
  initial_view: "wrist" | "multi_view";
  temperature: number;
  record_video: boolean;
  step: number;
  tool_calls_count: number;
  elapsed_s: number;
  last_llm_ms: number | null;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  available_models?: string[];
  final_message: string | null;
  error: string | null;
  last_episode?: EpisodeMeta | null;
  trace_path: string | null;
  events: VlmStepEvent[];
}
