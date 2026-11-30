export type ControlMode =
  | "disconnected"
  | "idle"
  | "hold"
  | "joint"
  | "cartesian"
  | "guide"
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
  tau_nm: number;
  temp_c: number;
  mode: number;
  error_code: number;
}

export interface TcpState {
  xyz_m: [number, number, number];
  rpy_rad: [number, number, number];
  rpy_deg: [number, number, number];
  target_xyz_m: [number, number, number];
  target_rpy_deg: [number, number, number];
  links: Record<string, [number, number, number]>;
}

export interface ArmLimits {
  lower_rad: number[];
  upper_rad: number[];
  lower_deg: number[];
  upper_deg: number[];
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
  fault: string | null;
  speed_scale: number;
  gravity_comp: boolean;
  gravity_scale: number;
  operator_yaw_deg: number;
  camera: string | null;
  limits: ArmLimits;
  joints: JointTelemetry[];
  tcp: TcpState | null;
  gripper: GripperState | null;
}

export interface CameraInfo {
  name: string;
  device: string;
  label: string;
  exists: boolean;
  mock: boolean;
  active: boolean;
  error: string | null;
}
