import { useRef } from 'react';
import type { Example } from './api';
import { Icon } from './Icons';

const QUICK_COUNT = 4;

export function shuffleExamples(entries: Example[]) {
  const shuffled = [...entries];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
}

export function ExamplePicker({ entries, selectedId, disabled, onChoose }: {
  entries: Example[];
  selectedId?: string;
  disabled: boolean;
  onChoose: (entry: Example) => void;
}) {
  const picker = useRef<HTMLDialogElement>(null);
  const quick = entries.slice(0, QUICK_COUNT);
  const more = entries.slice(QUICK_COUNT);

  function tile(entry: Example, inDialog = false) {
    const active = selectedId === entry.id;
    return <button type="button" key={entry.id} className="example" aria-pressed={active} disabled={disabled}
      title={entry.class_name} onClick={() => {
        onChoose(entry);
        if (inDialog) picker.current?.close();
      }}>
      <span className="example-image"><img src={entry.url} alt="" loading={inDialog ? 'lazy' : undefined} />
        {active && <span className="selected-mark"><Icon name="check" /></span>}
      </span>
      <span className="example-name">{entry.class_name}</span>
    </button>;
  }

  return <>
    <div className="example-grid">
      {quick.map((entry) => tile(entry))}
      {more.length > 0 && <button type="button" className="example example-more" aria-haspopup="dialog" disabled={disabled}
        onClick={(event) => {
          // Some touch browsers do not focus buttons on tap; give the dialog a return target.
          event.currentTarget.focus({ preventScroll: true });
          picker.current?.showModal();
        }}>
        <Icon name="image" /><span>更多实例图片</span>
      </button>}
    </div>
    {more.length > 0 && <dialog ref={picker} className="example-picker" aria-labelledby="example-picker-title">
      <div className="example-picker-content">
        <header className="example-picker-heading">
          <div><h3 id="example-picker-title">更多实例图片</h3><p>还有 {more.length} 张，点击图片即可预览</p></div>
          <button type="button" className="example-picker-close" aria-label="关闭更多实例图片"
            onClick={() => picker.current?.close()}><Icon name="close" /></button>
        </header>
        <div className="example-picker-grid">{more.map((entry) => tile(entry, true))}</div>
      </div>
    </dialog>}
  </>;
}
