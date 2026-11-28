import { useEffect, useRef, useState } from 'react';
import type { DragEvent } from 'react';
import { request } from './api';
import type { Example, Health, ModelInfo, Prediction } from './api';
import { validateFile } from './display';
import { prepareUpload } from './prepareUpload';
import { Icon } from './Icons';
import { ExamplePicker, shuffleExamples } from './ExamplePicker';
import { Result } from './Result';

const DEFAULT_LIMIT = 8 * 1024 ** 2;
const DEFAULT_FORMATS = ['JPEG', 'PNG', 'WEBP'];
type Selection = { kind: 'upload'; file: File } | { kind: 'example'; entry: Example };
type ErrorNotice = { source: 'input' | 'recognition'; message: string };
const describeError = (error: unknown) => error instanceof Error ? error.message : '暂时无法识别，请重试。';

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [connection, setConnection] = useState<'loading' | 'online' | 'offline'>('loading');
  const [catalog, setCatalog] = useState<Example[] | null>(null);
  const [catalogError, setCatalogError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [objectUrl, setObjectUrl] = useState<string>();
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [error, setError] = useState<ErrorNotice | null>(null);
  const [phase, setPhase] = useState<'compressing' | 'recognizing' | null>(null);
  const busy = phase !== null;
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const submitLock = useRef(false);

  useEffect(() => {
    const controller = new AbortController();
    const init = { signal: controller.signal };
    request<Health>('/api/health', init).then((data) => {
      if (!controller.signal.aborted) { setHealth(data); setConnection(data.model_loaded ? 'online' : 'offline'); }
    }).catch(() => { if (!controller.signal.aborted) { setHealth(null); setConnection('offline'); } });
    request<ModelInfo>('/api/model', init).then(setModel).catch(() => {});
    request<{ examples: Example[] }>('/api/examples', init).then((data) => {
      if (!controller.signal.aborted) { setCatalog(shuffleExamples(data.examples)); setCatalogError(false); }
    }).catch(() => { if (!controller.signal.aborted) setCatalogError(true); });
    return () => controller.abort();
  }, [attempt]);

  const localFile = selection?.kind === 'upload' ? selection.file : null;
  useEffect(() => {
    if (!localFile) { setObjectUrl(undefined); return; }
    const url = URL.createObjectURL(localFile);
    setObjectUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [localFile]);

  const maxBytes = model?.max_file_bytes ?? DEFAULT_LIMIT;
  const formats = model?.formats ?? DEFAULT_FORMATS;
  const preview = selection?.kind === 'example' ? selection.entry.url : selection?.kind === 'upload' ? objectUrl : undefined;
  const selectedName = selection?.kind === 'example' ? selection.entry.class_name : localFile?.name;

  function choose(value: Selection | null) {
    if (submitLock.current) return;
    setSelection(value);
    setPrediction(null);
    setError(null);
  }

  function chooseFiles(files: FileList | null) {
    if (!files?.length || submitLock.current) return;
    if (files.length > 1) { choose(null); setError({ source: 'input', message: '一次只能识别一张图片，请选择单个文件。' }); return; }
    const file = files[0];
    const message = validateFile(file, maxBytes, formats);
    if (message) { choose(null); setError({ source: 'input', message }); return; }
    choose({ kind: 'upload', file });
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    chooseFiles(event.dataTransfer.files);
  }

  async function identify() {
    if (!selection || submitLock.current || connection !== 'online') return;
    submitLock.current = true;
    setPhase(selection.kind === 'upload' ? 'compressing' : 'recognizing');
    setError(null);
    setPrediction(null);
    try {
      let image: Blob;
      let filename: string;
      if (selection.kind === 'upload') {
        const upload = await prepareUpload(selection.file);
        image = upload;
        filename = upload.name;
        setPhase('recognizing');
      } else {
        const response = await fetch(selection.entry.url);
        if (!response.ok) throw new Error('无法读取这张示例图片，请换一张重试。');
        image = await response.blob();
        filename = selection.entry.name;
      }
      const form = new FormData();
      form.append('file', image, filename);
      setPrediction(await request<Prediction>('/api/predict', { method: 'POST', body: form }));
    } catch (cause) { setError({ source: 'recognition', message: describeError(cause) }); }
    finally { submitLock.current = false; setPhase(null); }
  }

  const recognitionError = error?.source === 'recognition' ? error : null;

  return <>
    <a className="skip" href="#workbench">跳到图片识别</a>
    <header className="site-header" id="home"><div className="container nav-wrap">
      <a className="brand" href="#home"><span className="brand-icon"><Icon name="gem" /></span>GEMSTONE LAB</a>
      <nav aria-label="主导航"><a className="nav-active" href="#workbench">图片识别</a><a href="#model">模型介绍</a><a href="#guide">使用说明</a><a className="about-link" href="#about">关于</a></nav>
    </div></header>
    <main className="container">
      <section className="intro" aria-labelledby="page-title">
        <div>
          <p className="eyebrow"><span /> IMAGE CLASSIFICATION</p>
          <h1 id="page-title">宝石图像识别</h1>
          <p className="lede">上传一张宝石照片，或用示例试一试。查看模型给出的前五个候选类别。</p>
        </div>
        <div className="service" role="status"><span className={`status-dot ${connection}`} />
          {connection === 'online' ? <><strong>云端模型已就绪</strong><span className="device">{health?.device.toUpperCase()}</span></>
            : connection === 'loading' ? <span>正在连接模型</span> : <><span>本地服务未连接</span>
              <button type="button" onClick={() => { setConnection('loading'); setCatalogError(false); setAttempt((n) => n + 1); }}>重试</button></>}
        </div>
      </section>
      <div className="workbench" id="workbench">
        <section className="panel input" aria-labelledby="input-title">
          <div className="panel-heading"><div className="step"><span>01</span><h2 id="input-title">选择图片</h2></div><span className="micro">INPUT IMAGE</span></div>
          <input ref={fileInput} type="file" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" hidden
            onChange={(event) => { chooseFiles(event.currentTarget.files); event.currentTarget.value = ''; }} />
          <div className={`image-area ${dragging ? 'dragging' : ''} ${preview ? 'has-image' : ''}`}
            onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true); }}
            onDragLeave={() => setDragging(false)} onDrop={onDrop}>
            {preview ? <div className="preview">
              <img src={preview} alt="待识别图片预览" onError={() => selection?.kind === 'upload' && setError((current) => current?.source === 'recognition' ? current : { source: 'input', message: '这张图片无法预览，请检查文件是否损坏。' })} />
              <div className="preview-info"><span className="preview-name" title={selectedName}><Icon name="image" />{selectedName}</span>
                <button type="button" disabled={busy} onClick={() => fileInput.current?.click()}>更换</button>
                <button type="button" disabled={busy} className="remove" aria-label="删除已选图片" onClick={() => choose(null)}><Icon name="close" /></button>
              </div>
            </div> : <button className="upload" type="button" aria-labelledby="upload-title" aria-describedby="upload-hint"
              disabled={busy} onClick={() => fileInput.current?.click()}>
              <span className="upload-icon"><Icon name="upload" /></span><strong id="upload-title">点击上传图片</strong>
              <span>也可以把图片拖到这里</span>
              <small id="upload-hint">请选择主体清晰、构图居中的宝石图片。</small>
              <small>JPG / JPEG / PNG / WEBP · ≤ {maxBytes / 1024 ** 2} MB</small>
            </button>}
          </div>
          <div className="examples">
            <div className="examples-heading"><h3>试用示例图片</h3><span>点击选中，再点取消</span></div>
            {catalog?.length ? <ExamplePicker entries={catalog} disabled={busy}
              selectedId={selection?.kind === 'example' ? selection.entry.id : undefined}
              onChoose={(entry) => choose(selection?.kind === 'example' && selection.entry.id === entry.id
                ? null : { kind: 'example', entry })} /> : <p className="example-message">{catalogError ? '示例暂时无法读取，你仍可选择本地图片。' : catalog ? '暂无示例。' : '正在加载示例…'}</p>}
          </div>
          {error && <p className={recognitionError ? 'error recognition-error-inline' : 'error'} role="alert">{error.message}</p>}
          <button type="button" className="identify" disabled={!selection || busy || connection !== 'online'} onClick={identify}>
            {busy ? <><span className="spinner" />{phase === 'compressing' ? '正在压缩图片…' : '正在识别…'}</> : <>开始识别<Icon name="arrow" /></>}
          </button>
        </section>
        <Result prediction={prediction} busy={busy} preparing={phase === 'compressing'} image={preview} error={recognitionError} />
      </div>
      <div className="details">
        <section id="model" aria-labelledby="model-title"><p className="eyebrow">MODEL</p><h2 id="model-title">模型介绍</h2>
          {model ? <><p>{model.architecture} CNN 在已知的 {model.class_count} 类宝石中做图像分类。</p>
            <p>图片会按原模型流程将短边缩放到 {model.resize_size} 像素，再中心裁剪为 {model.input_size} × {model.input_size}。</p></>
            : <p>连接本地服务后会显示模型规格。</p>}
        </section>
        <section id="guide" aria-labelledby="guide-title"><p className="eyebrow">QUICK GUIDE</p><h2 id="guide-title">使用说明</h2>
          <p>选择主体清晰的单张照片，或点选示例，再点击「开始识别」。</p>
          <p>识别在本机完成，上传文件不会保存。此工具不能识别训练类别之外的宝石，也不能替代专业鉴定。</p>
        </section>
      </div>
    </main>
    <footer id="about"><div className="container footer-inner"><div><strong>GEMSTONE LAB</strong><p>本地宝石图像分类演示 · PaddlePaddle / FastAPI / React</p></div>
      <a href="https://github.com/7258AL1S/gemstone-lab" target="_blank" rel="noreferrer">项目仓库 <Icon name="external" /></a></div></footer>
  </>;
}
