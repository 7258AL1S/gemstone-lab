export interface Health { status: 'ok'; model_loaded: boolean; device: string; class_count: number }
export interface ModelInfo {
  architecture: string; input_size: number; resize_size: number; class_count: number;
  max_file_bytes: number; max_edge: number; max_pixels: number; formats: string[];
}
export interface Example { id: string; name: string; class_name: string; url: string }
export interface Score { class_id: number; class_name: string; probability: number }
export type PredictionWarning = 'non_gem' | 'out_of_scope' | 'uncertain' | 'check_unavailable';
export interface Prediction {
  success: true; predicted_class: string; confidence: number; inference_time_ms: number;
  device: string; top5: Score[]; warning?: PredictionWarning;
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try { response = await fetch(path, init); }
  catch (cause) {
    if (init?.signal?.aborted) throw cause;
    throw new Error('无法连接本地识别服务，请检查后端是否已启动。');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : '本地服务暂不可用，请稍后重试。');
  }
  return response.json() as Promise<T>;
}
