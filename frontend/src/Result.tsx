import { useEffect, useRef } from 'react';
import type { Prediction, PredictionWarning } from './api';
import { formatProbability } from './display';
import { Icon } from './Icons';

function scrollToResult(section: HTMLElement) {
  const start = window.scrollY;
  const viewport = document.documentElement;
  const margin = parseFloat(getComputedStyle(section).scrollMarginTop) || 0;
  const destination = Math.max(0, Math.min(start + section.getBoundingClientRect().top - margin,
    viewport.scrollHeight - viewport.clientHeight));
  const distance = destination - start;
  if (Math.abs(distance) < 1) return;

  // Animate explicitly so the OS motion preference does not change this one transition.
  const duration = 380;
  const started = performance.now();
  let frame: number;
  function stop() {
    cancelAnimationFrame(frame);
    window.removeEventListener('touchstart', stop);
    window.removeEventListener('wheel', stop);
  }
  function step(now: number) {
    const progress = Math.min(1, Math.max(0, (now - started) / duration));
    const eased = progress < 0.5 ? 4 * progress ** 3 : 1 - (-2 * progress + 2) ** 3 / 2;
    window.scrollTo(0, start + distance * eased);
    if (progress < 1) frame = requestAnimationFrame(step);
    else stop();
  }
  window.addEventListener('touchstart', stop, { passive: true });
  window.addEventListener('wheel', stop, { passive: true });
  frame = requestAnimationFrame(step);
  return stop;
}

const uncertainCopy = ['暂无法确认图片是否适合识别', '这条提醒不代表图中没有宝石；以下候选仅供参考。'];
const warningCopy: Record<PredictionWarning, string[]> = {
  non_gem: ['这张图很可能不包含宝石', '以下是模型在 25 个宝石类别中的排序，不代表图中存在宝石。'],
  out_of_scope: ['无法确认是否属于系统支持的 25 类', '以下候选仅供参考，不是品种鉴定。'],
  uncertain: uncertainCopy,
  check_unavailable: uncertainCopy,
};

export function Result({ prediction, busy, preparing, image, error }: {
  prediction: Prediction | null; busy: boolean; preparing: boolean; image?: string; error: { message: string } | null;
}) {
  const section = useRef<HTMLElement>(null);
  const imageWarning = prediction?.warning ? warningCopy[prediction.warning] : undefined;
  const lowConfidence = prediction !== null && prediction.confidence < 0.5;
  const hasWarning = Boolean(imageWarning) || lowConfidence;
  useEffect(() => {
    if ((prediction || error) && section.current && window.matchMedia('(max-width: 660px)').matches) {
      return scrollToResult(section.current);
    }
  }, [prediction, error]);
  return <section ref={section} className="panel result" aria-labelledby="result-title" aria-busy={busy}>
    <div className="panel-heading">
      <div className="step"><span>02</span><h2 id="result-title">识别结果</h2></div>
      <span className="micro">TOP 5</span>
    </div>
    {prediction ? <div className="result-body" aria-live="polite">
      {hasWarning && <div className="result-warning">
        <span className="result-warning-icon" aria-hidden="true">!</span>
        <div className="result-warning-messages">
          {imageWarning && <div><h3>{imageWarning[0]}</h3><p>{imageWarning[1]}</p></div>}
          {lowConfidence && <div><h3>识别置信度较低</h3><p>模型对第一候选把握较低，建议换一张清晰、主体突出的照片再试。</p></div>}
        </div>
      </div>}
      <div className="top-result">
        <div className="result-thumb">{image && <img src={image} alt="本次识别的原始图片" />}</div>
        <div className="top-text"><p className="micro">{hasWarning ? '第一候选' : '最可能的类别'}</p><h3>{prediction.predicted_class}</h3>
          <p><strong>{formatProbability(prediction.confidence)}</strong> {hasWarning ? '模型分数' : '模型置信度'}</p></div>
      </div>
      <div className="ranking-heading"><h3>候选类别</h3><span>{hasWarning ? '模型分数' : '预测概率'}</span></div>
      <ol className="ranking" aria-label="Top 5 预测">
        {prediction.top5.map((score, index) => <li key={score.class_id}>
          <span className="rank">0{index + 1}</span>
          <div className="rank-main"><div className="rank-line"><span>{score.class_name}</span>
            <span>{formatProbability(score.probability)}</span></div>
            <div className="track" aria-hidden="true"><div style={{ width: `${score.probability * 100}%` }} /></div>
          </div>
        </li>)}
      </ol>
      <div className="run-info"><Icon name="chip" /><span>{prediction.device}</span><span>推理耗时 <strong>{prediction.inference_time_ms.toFixed(2)} ms</strong></span></div>
    </div> : <>
      <div className={`result-empty${error ? ' result-empty-with-error' : ''}`} role="status">
        <div className="result-icon">{busy ? <span className="spinner" /> : <Icon name="scan" />}</div>
        <h3>{preparing ? '正在压缩图片' : busy ? '正在分析图片' : '等待识别'}</h3>
        <p>{preparing ? '正在浏览器内缩小图片，尚未上传。' : busy ? '正在提交图片并等待模型结果，请稍候。' : '选好图片后，点击「开始识别」。'}</p>
      </div>
      {error && <div className="result-empty result-failure">
        <div className="result-icon"><Icon name="close" /></div>
        <h3>识别失败</h3>
        <p className="error" role="alert">{error.message}</p>
      </div>}
    </>}
    <p className="result-note">模型置信度不等于鉴定准确率，结果仅供参考。</p>
  </section>;
}
